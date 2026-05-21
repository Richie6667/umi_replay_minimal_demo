#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Correspondence:
    name: str
    side: str
    index: int
    time_s: float
    source_m: np.ndarray
    target_m: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Apply hand/TCP offsets and optional multi-point paper-grid alignment "
            "to a replay NPZ trajectory."
        )
    )
    parser.add_argument("trajectory", type=Path, help="Input replay .npz trajectory.")
    parser.add_argument("--config", type=Path, help="Scene config JSON.")
    parser.add_argument("--out", type=Path, required=True, help="Output aligned replay .npz.")
    parser.add_argument("--csv-out", type=Path, help="Optional CSV output.")
    parser.add_argument("--summary-out", type=Path, help="Optional JSON summary.")
    parser.add_argument("--experiment", default="large_1", choices=("large_1",))
    parser.add_argument(
        "--auto-large-1",
        action="store_true",
        help=(
            "Use current large_1 assumptions: left home, right home, left pick A, "
            "right pick B, left place C top, right place D top."
        ),
    )
    parser.add_argument(
        "--fit",
        choices=("rigid", "similarity", "affine"),
        default="similarity",
        help="XY transform fitted from correspondences.",
    )
    parser.add_argument(
        "--z-mode",
        choices=("none", "translate"),
        default="translate",
        help="How to align Z after XY fitting.",
    )
    parser.add_argument(
        "--left-local-tcp-offset",
        nargs=3,
        type=float,
        metavar=("DX", "DY", "DZ"),
        default=(0.0, 0.0, 0.0),
        help="Local-frame offset added to left positions before multi-point fitting.",
    )
    parser.add_argument(
        "--right-local-tcp-offset",
        nargs=3,
        type=float,
        metavar=("DX", "DY", "DZ"),
        default=(0.0, 0.0, 0.0),
        help="Local-frame offset added to right positions before multi-point fitting.",
    )
    parser.add_argument(
        "--no-apply-fit",
        action="store_true",
        help="Only apply local TCP offsets and report correspondence residuals.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.auto_large_1 is False and not args.no_apply_fit:
        raise SystemExit("Currently provide --auto-large-1 for multi-point fitting.")
    arrays = load_npz_arrays(args.trajectory)
    original = {key: value.copy() for key, value in arrays.items()}

    arrays["left_pos"] = apply_local_offset(
        arrays["left_pos"],
        arrays["left_quat_wxyz"],
        np.asarray(args.left_local_tcp_offset, dtype=float),
    )
    arrays["right_pos"] = apply_local_offset(
        arrays["right_pos"],
        arrays["right_quat_wxyz"],
        np.asarray(args.right_local_tcp_offset, dtype=float),
    )

    correspondences = make_auto_large_1_correspondences(arrays, args.config)
    before = residual_summary(correspondences)
    transform_summary = None

    if not args.no_apply_fit:
        if args.fit == "affine":
            matrix, offset = fit_xy_affine(correspondences)
            arrays["left_pos"] = apply_xy_affine(arrays["left_pos"], matrix, offset)
            arrays["right_pos"] = apply_xy_affine(arrays["right_pos"], matrix, offset)
            yaw_rad = rotation_angle_from_affine(matrix)
            scale = None
            transform_summary = {
                "fit": args.fit,
                "matrix_2x2": matrix.tolist(),
                "offset_xy_m": offset.tolist(),
                "approx_yaw_rad": yaw_rad,
                "approx_yaw_deg": math.degrees(yaw_rad),
            }
        else:
            scale, rot, offset = fit_xy_rigid_or_similarity(
                correspondences,
                allow_scale=args.fit == "similarity",
            )
            arrays["left_pos"] = apply_xy_similarity(arrays["left_pos"], scale, rot, offset)
            arrays["right_pos"] = apply_xy_similarity(arrays["right_pos"], scale, rot, offset)
            yaw_rad = math.atan2(rot[1, 0], rot[0, 0])
            yaw_quat = yaw_to_quat_wxyz(yaw_rad)
            arrays["left_quat_wxyz"] = normalize_quat(
                quat_multiply(np.tile(yaw_quat, (len(arrays["time"]), 1)), arrays["left_quat_wxyz"])
            )
            arrays["right_quat_wxyz"] = normalize_quat(
                quat_multiply(np.tile(yaw_quat, (len(arrays["time"]), 1)), arrays["right_quat_wxyz"])
            )
            transform_summary = {
                "fit": args.fit,
                "scale_xy": float(scale),
                "rotation_2x2": rot.tolist(),
                "yaw_rad": yaw_rad,
                "yaw_deg": math.degrees(yaw_rad),
                "offset_xy_m": offset.tolist(),
            }

        if args.z_mode == "translate":
            z_offset = fit_z_translation(correspondences)
            arrays["left_pos"][:, 2] += z_offset
            arrays["right_pos"][:, 2] += z_offset
            transform_summary["z_mode"] = "translate"
            transform_summary["z_offset_m"] = float(z_offset)
        else:
            transform_summary["z_mode"] = "none"

    after_correspondences = make_auto_large_1_correspondences(arrays, args.config)
    after = residual_summary(after_correspondences)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    print(f"wrote {args.out}")
    if args.csv_out:
        write_csv(args.csv_out, arrays)
        print(f"wrote {args.csv_out}")

    summary = {
        "input": str(args.trajectory),
        "output": str(args.out),
        "config": str(args.config) if args.config else None,
        "experiment": args.experiment,
        "left_local_tcp_offset_m": list(map(float, args.left_local_tcp_offset)),
        "right_local_tcp_offset_m": list(map(float, args.right_local_tcp_offset)),
        "transform": transform_summary,
        "before": before,
        "after": after,
        "correspondences_before": [correspondence_to_dict(item) for item in correspondences],
        "correspondences_after": [correspondence_to_dict(item) for item in after_correspondences],
        "source_start_left_m": original["left_pos"][0].tolist(),
        "source_start_right_m": original["right_pos"][0].tolist(),
        "output_start_left_m": arrays["left_pos"][0].tolist(),
        "output_start_right_m": arrays["right_pos"][0].tolist(),
    }
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.summary_out}")
    else:
        print(json.dumps({"before": before, "after": after}, indent=2))


def load_npz_arrays(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    arrays = {key: np.asarray(data[key]).copy() for key in data.files}
    for key in ("time", "left_pos", "left_quat_wxyz", "right_pos", "right_quat_wxyz"):
        if key not in arrays:
            raise SystemExit(f"Missing required key {key!r} in {path}")
    return arrays


def load_scene_config(path: Path | None):
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from umi.config import load_config

    return load_config(path)


def make_auto_large_1_correspondences(arrays: dict[str, np.ndarray], config_path: Path | None) -> list[Correspondence]:
    config = load_scene_config(config_path)

    def block_tcp(name: str, layers: int = 0) -> np.ndarray:
        center = np.asarray(config.block(name).center_m(z_layers=layers), dtype=float)
        return center - np.asarray(config.tcp_to_block_center_m, dtype=float)

    specs = [
        ("left_home", "left", 0, np.asarray(config.left_home_m, dtype=float)),
        ("right_home", "right", 0, np.asarray(config.right_home_m, dtype=float)),
        ("left_pick_A", "left", None, block_tcp("A")),
        ("right_pick_B", "right", None, block_tcp("B")),
        ("left_place_C_top", "left", None, block_tcp("C", layers=1)),
        ("right_place_D_top", "right", None, block_tcp("D", layers=1)),
        ("left_final_home", "left", len(arrays["time"]) - 1, np.asarray(config.left_home_m, dtype=float)),
        ("right_final_home", "right", len(arrays["time"]) - 1, np.asarray(config.right_home_m, dtype=float)),
    ]
    out = []
    for name, side, index, target in specs:
        key = f"{side}_pos"
        if index is None:
            index = int(np.argmin(np.linalg.norm(arrays[key] - target[None], axis=1)))
        source = np.asarray(arrays[key][index], dtype=float)
        out.append(
            Correspondence(
                name=name,
                side=side,
                index=int(index),
                time_s=float(arrays["time"][index]),
                source_m=source,
                target_m=np.asarray(target, dtype=float),
            )
        )
    return out


def fit_xy_rigid_or_similarity(
    correspondences: list[Correspondence],
    *,
    allow_scale: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    source = np.stack([item.source_m[:2] for item in correspondences], axis=0)
    target = np.stack([item.target_m[:2] for item in correspondences], axis=0)
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    cov = source_centered.T @ target_centered / len(source)
    u, _, vt = np.linalg.svd(cov)
    det = np.linalg.det(vt.T @ u.T)
    sign = np.diag([1.0, 1.0 if det >= 0.0 else -1.0])
    rot = vt.T @ sign @ u.T
    if allow_scale:
        denom = float(np.sum(source_centered * source_centered) / len(source))
        scale = float(np.trace(np.diag(np.linalg.svd(cov, compute_uv=False)) @ sign) / max(denom, 1e-12))
    else:
        scale = 1.0
    offset = target_mean - scale * rot @ source_mean
    return scale, rot, offset


def fit_xy_affine(correspondences: list[Correspondence]) -> tuple[np.ndarray, np.ndarray]:
    source = np.stack([item.source_m[:2] for item in correspondences], axis=0)
    target = np.stack([item.target_m[:2] for item in correspondences], axis=0)
    design = np.concatenate([source, np.ones((len(source), 1))], axis=1)
    params, *_ = np.linalg.lstsq(design, target, rcond=None)
    matrix = params[:2].T
    offset = params[2]
    return matrix, offset


def fit_z_translation(correspondences: list[Correspondence]) -> float:
    return float(np.mean([item.target_m[2] - item.source_m[2] for item in correspondences]))


def apply_xy_similarity(pos: np.ndarray, scale: float, rot: np.ndarray, offset: np.ndarray) -> np.ndarray:
    out = np.asarray(pos, dtype=float).copy()
    out[:, :2] = scale * (out[:, :2] @ rot.T) + offset[None]
    return out


def apply_xy_affine(pos: np.ndarray, matrix: np.ndarray, offset: np.ndarray) -> np.ndarray:
    out = np.asarray(pos, dtype=float).copy()
    out[:, :2] = out[:, :2] @ matrix.T + offset[None]
    return out


def rotation_angle_from_affine(matrix: np.ndarray) -> float:
    u, _, vt = np.linalg.svd(matrix)
    rot = u @ vt
    return float(math.atan2(rot[1, 0], rot[0, 0]))


def apply_local_offset(pos: np.ndarray, quat_wxyz: np.ndarray, offset: np.ndarray) -> np.ndarray:
    if float(np.linalg.norm(offset)) < 1e-12:
        return np.asarray(pos, dtype=float).copy()
    return np.asarray(pos, dtype=float) + rotate_vectors(quat_wxyz, np.tile(offset, (len(pos), 1)))


def rotate_vectors(quat_wxyz: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    q = normalize_quat(quat_wxyz)
    vq = np.concatenate([np.zeros((len(vectors), 1), dtype=float), np.asarray(vectors, dtype=float)], axis=1)
    return quat_multiply(quat_multiply(q, vq), quat_conjugate(q))[:, 1:]


def quat_conjugate(quat: np.ndarray) -> np.ndarray:
    out = np.asarray(quat, dtype=float).copy()
    out[..., 1:] *= -1.0
    return out


def yaw_to_quat_wxyz(yaw_rad: float) -> np.ndarray:
    half = yaw_rad * 0.5
    return np.asarray((math.cos(half), 0.0, 0.0, math.sin(half)), dtype=float)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def normalize_quat(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=float)
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-12, 1.0, norm)
    return quat / norm


def residual_summary(correspondences: list[Correspondence]) -> dict[str, object]:
    rows = []
    errors = []
    xy_errors = []
    for item in correspondences:
        delta = item.source_m - item.target_m
        err = float(np.linalg.norm(delta))
        xy_err = float(np.linalg.norm(delta[:2]))
        errors.append(err)
        xy_errors.append(xy_err)
        rows.append(
            {
                "name": item.name,
                "side": item.side,
                "index": item.index,
                "time_s": item.time_s,
                "source_m": item.source_m.tolist(),
                "target_m": item.target_m.tolist(),
                "delta_m": delta.tolist(),
                "error_m": err,
                "xy_error_m": xy_err,
            }
        )
    return {
        "points": rows,
        "mean_error_m": float(np.mean(errors)) if errors else 0.0,
        "max_error_m": float(np.max(errors)) if errors else 0.0,
        "mean_xy_error_m": float(np.mean(xy_errors)) if xy_errors else 0.0,
        "max_xy_error_m": float(np.max(xy_errors)) if xy_errors else 0.0,
    }


def correspondence_to_dict(item: Correspondence) -> dict[str, object]:
    return {
        "name": item.name,
        "side": item.side,
        "index": item.index,
        "time_s": item.time_s,
        "source_m": item.source_m.tolist(),
        "target_m": item.target_m.tolist(),
    }


def write_csv(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "t",
        "left_x",
        "left_y",
        "left_z",
        "left_qw",
        "left_qx",
        "left_qy",
        "left_qz",
        "left_gripper",
        "right_x",
        "right_y",
        "right_z",
        "right_qw",
        "right_qx",
        "right_qy",
        "right_qz",
        "right_gripper",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(len(arrays["time"])):
            writer.writerow(
                {
                    "t": float(arrays["time"][i]),
                    "left_x": float(arrays["left_pos"][i, 0]),
                    "left_y": float(arrays["left_pos"][i, 1]),
                    "left_z": float(arrays["left_pos"][i, 2]),
                    "left_qw": float(arrays["left_quat_wxyz"][i, 0]),
                    "left_qx": float(arrays["left_quat_wxyz"][i, 1]),
                    "left_qy": float(arrays["left_quat_wxyz"][i, 2]),
                    "left_qz": float(arrays["left_quat_wxyz"][i, 3]),
                    "left_gripper": float(arrays.get("left_gripper", np.zeros(len(arrays["time"])))[i]),
                    "right_x": float(arrays["right_pos"][i, 0]),
                    "right_y": float(arrays["right_pos"][i, 1]),
                    "right_z": float(arrays["right_pos"][i, 2]),
                    "right_qw": float(arrays["right_quat_wxyz"][i, 0]),
                    "right_qx": float(arrays["right_quat_wxyz"][i, 1]),
                    "right_qy": float(arrays["right_quat_wxyz"][i, 2]),
                    "right_qz": float(arrays["right_quat_wxyz"][i, 3]),
                    "right_gripper": float(arrays.get("right_gripper", np.zeros(len(arrays["time"])))[i]),
                }
            )


if __name__ == "__main__":
    main()
