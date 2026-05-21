#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEFT_TOPIC = "/slam/path/global/left_tcp"
DEFAULT_RIGHT_TOPIC = "/slam/path/global/right_tcp"
DEFAULT_CAMERA_T_TCP = np.asarray(
    (
        (0.0, -1.0, 0.0, 0.0275),
        (0.0, 0.0, -1.0, 0.036),
        (1.0, 0.0, 0.0, 0.05657),
        (0.0, 0.0, 0.0, 1.0),
    ),
    dtype=float,
)
DEFAULT_CAMERA_T_IMU = np.asarray(
    (
        (0.0, 1.0, 0.0, 0.0083),
        (0.0, 0.0, -1.0, 0.0182),
        (-1.0, 0.0, 0.0, -0.0392),
        (0.0, 0.0, 0.0, 1.0),
    ),
    dtype=float,
)


@dataclass(frozen=True)
class PoseSeries:
    time_s: np.ndarray
    pos_m: np.ndarray
    quat_wxyz: np.ndarray
    frame_ids: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a ROS 2 bag containing left/right TCP PoseStamped or Path topics "
            "into the NPZ/CSV trajectory format accepted by python -m umi.replay."
        )
    )
    parser.add_argument("bag", type=Path, help="ROS 2 bag directory containing metadata.yaml.")
    parser.add_argument("--config", type=Path, help="Scene config JSON. Defaults to built-in measured values.")
    parser.add_argument("--out", type=Path, required=True, help="Output replay trajectory .npz path.")
    parser.add_argument(
        "--csv-out",
        type=Path,
        help="Optional CSV copy using the column names accepted by umi.trajectory.load_trajectory.",
    )
    parser.add_argument("--summary-out", type=Path, help="Optional JSON conversion summary.")
    parser.add_argument("--left-topic", default=DEFAULT_LEFT_TOPIC)
    parser.add_argument("--right-topic", default=DEFAULT_RIGHT_TOPIC)
    parser.add_argument(
        "--source-frame",
        choices=("tcp", "camera", "imu"),
        default="tcp",
        help=(
            "Frame represented by the input pose topics. tcp means positions are already TCP. "
            "camera applies camera_T_tcp. imu applies imu_T_tcp derived from camera_T_imu."
        ),
    )
    parser.add_argument(
        "--source-orientation",
        choices=("transform", "keep"),
        default="transform",
        help=(
            "When --source-frame is camera/imu, transform also composes the source_T_tcp "
            "rotation into output quaternions; keep only applies the local translation and "
            "preserves the input orientation before global frame alignment."
        ),
    )
    parser.add_argument(
        "--camera-tcp-matrix",
        nargs=16,
        type=float,
        metavar="V",
        help="Row-major 4x4 camera_T_tcp matrix. Defaults to the provided UMI hand-eye matrix.",
    )
    parser.add_argument(
        "--camera-imu-matrix",
        nargs=16,
        type=float,
        metavar="V",
        help="Row-major 4x4 camera_T_imu matrix. Defaults to the provided camera-to-IMU matrix.",
    )
    parser.add_argument(
        "--rate-hz",
        type=float,
        default=30.0,
        help="Uniform output sample rate. Use 0 to keep the merged source timestamps.",
    )
    parser.add_argument(
        "--timestamp-source",
        choices=("header", "bag"),
        default="header",
        help="Use ROS message header timestamps when present, otherwise bag record timestamps.",
    )
    parser.add_argument(
        "--time-zero",
        choices=("overlap", "bag"),
        default="overlap",
        help="Set t=0 to the first overlapping left/right sample or the first bag sample.",
    )
    parser.add_argument(
        "--align-start-to-config",
        action="store_true",
        help="Translate each arm trajectory so its first sample matches config left_home_m/right_home_m.",
    )
    parser.add_argument(
        "--align-frame-to-config-starts",
        action="store_true",
        help=(
            "Apply one shared yaw+uniform-scale+translation transform that maps "
            "the real initial left/right TCP pair onto config left_home_m/right_home_m."
        ),
    )
    parser.add_argument(
        "--align-initial-pose-to-config",
        action="store_true",
        help=(
            "Apply a full SE(3) global transform T_global = T_config_init @ inv(T_vio_init) "
            "from one arm's first TCP pose. Use this for PoseStamped topics that are already "
            "gripper/TCP poses in their header.frame_id world."
        ),
    )
    parser.add_argument(
        "--align-initial-side",
        choices=("left", "right", "both"),
        default="right",
        help=(
            "Which arm's first pose to use for --align-initial-pose-to-config. "
            "both applies the same formula independently to left and right trajectories."
        ),
    )
    parser.add_argument(
        "--left-initial-quat-wxyz",
        nargs=4,
        type=float,
        metavar=("W", "X", "Y", "Z"),
        default=(1.0, 0.0, 0.0, 0.0),
        help="Measured left initial TCP orientation in MuJoCo/world frame, wxyz order.",
    )
    parser.add_argument(
        "--right-initial-quat-wxyz",
        nargs=4,
        type=float,
        metavar=("W", "X", "Y", "Z"),
        default=(1.0, 0.0, 0.0, 0.0),
        help="Measured right initial TCP orientation in MuJoCo/world frame, wxyz order.",
    )
    parser.add_argument(
        "--left-gripper",
        type=float,
        default=1.0,
        help="Constant normalized left gripper command. UMI v3 uses 1=open, 0=closed.",
    )
    parser.add_argument(
        "--right-gripper",
        type=float,
        default=1.0,
        help="Constant normalized right gripper command. UMI v3 uses 1=open, 0=closed.",
    )
    parser.add_argument(
        "--store",
        default="ros2_humble",
        choices=(
            "latest",
            "ros2_dashing",
            "ros2_eloquent",
            "ros2_foxy",
            "ros2_galactic",
            "ros2_humble",
            "ros2_iron",
            "ros2_jazzy",
        ),
        help="rosbags typestore to use for CDR deserialization.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    left, right, available_topics = read_bag_pose_series(
        args.bag,
        left_topic=args.left_topic,
        right_topic=args.right_topic,
        timestamp_source=args.timestamp_source,
        store=args.store,
    )
    time_grid_abs = make_time_grid(
        left.time_s,
        right.time_s,
        rate_hz=args.rate_hz,
    )
    if args.time_zero == "bag":
        zero_abs = min(float(left.time_s[0]), float(right.time_s[0]))
    else:
        zero_abs = float(time_grid_abs[0])

    left_pos = interp_position(left.time_s, left.pos_m, time_grid_abs)
    right_pos = interp_position(right.time_s, right.pos_m, time_grid_abs)
    left_quat = interp_quat(left.time_s, left.quat_wxyz, time_grid_abs)
    right_quat = interp_quat(right.time_s, right.quat_wxyz, time_grid_abs)
    source_transform_summary = None
    if args.source_frame != "tcp":
        source_T_tcp, source_transform_summary = source_to_tcp_transform(args)
        left_pos, left_quat = apply_pose_transform(
            left_pos,
            left_quat,
            source_T_tcp,
            orientation_mode=args.source_orientation,
        )
        right_pos, right_quat = apply_pose_transform(
            right_pos,
            right_quat,
            source_T_tcp,
            orientation_mode=args.source_orientation,
        )
        source_transform_summary["orientation_mode"] = args.source_orientation
    time_s = time_grid_abs - zero_abs
    time_s -= float(time_s[0])
    n = len(time_s)
    alignment_summary = None

    align_modes = [
        args.align_start_to_config,
        args.align_frame_to_config_starts,
        args.align_initial_pose_to_config,
    ]
    if sum(bool(item) for item in align_modes) > 1:
        raise SystemExit(
            "Choose only one alignment mode: --align-start-to-config, "
            "--align-frame-to-config-starts, or --align-initial-pose-to-config"
        )

    if args.align_initial_pose_to_config:
        config = load_scene_config(args.config)
        left_pos, right_pos, left_quat, right_quat, alignment_summary = align_initial_pose_to_config(
            left_pos,
            right_pos,
            left_quat,
            right_quat,
            side=args.align_initial_side,
            left_target=np.asarray(config.left_home_m, dtype=float),
            right_target=np.asarray(config.right_home_m, dtype=float),
            left_target_quat=np.asarray(args.left_initial_quat_wxyz, dtype=float),
            right_target_quat=np.asarray(args.right_initial_quat_wxyz, dtype=float),
            config_path=args.config,
        )
    elif args.align_frame_to_config_starts:
        config = load_scene_config(args.config)
        left_pos, right_pos, left_quat, right_quat, alignment_summary = align_frame_to_config_starts(
            left_pos,
            right_pos,
            left_quat,
            right_quat,
            left_target=np.asarray(config.left_home_m, dtype=float),
            right_target=np.asarray(config.right_home_m, dtype=float),
            config_path=args.config,
        )
    elif args.align_start_to_config:
        config = load_scene_config(args.config)
        left_target = np.asarray(config.left_home_m, dtype=float)
        right_target = np.asarray(config.right_home_m, dtype=float)
        left_start_before = left_pos[0].copy()
        right_start_before = right_pos[0].copy()
        left_offset = left_target - left_start_before
        right_offset = right_target - right_start_before
        left_pos = left_pos + left_offset
        right_pos = right_pos + right_offset
        alignment_summary = {
            "mode": "per_arm_translation_to_config_start",
            "config": str(args.config) if args.config else None,
            "left_target_m": left_target.tolist(),
            "right_target_m": right_target.tolist(),
            "left_start_before_m": left_start_before.tolist(),
            "right_start_before_m": right_start_before.tolist(),
            "left_offset_m": left_offset.tolist(),
            "right_offset_m": right_offset.tolist(),
            "left_start_after_m": left_pos[0].tolist(),
            "right_start_after_m": right_pos[0].tolist(),
        }

    arrays = {
        "time": time_s,
        "left_pos": left_pos,
        "left_quat_wxyz": left_quat,
        "left_gripper": np.full(n, float(args.left_gripper), dtype=float),
        "left_arm_qpos": np.zeros((n, 7), dtype=float),
        "right_pos": right_pos,
        "right_quat_wxyz": right_quat,
        "right_gripper": np.full(n, float(args.right_gripper), dtype=float),
        "right_arm_qpos": np.zeros((n, 7), dtype=float),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    print(f"wrote {args.out}")

    if args.csv_out:
        write_csv(args.csv_out, arrays)
        print(f"wrote {args.csv_out}")

    summary = {
        "bag": str(args.bag),
        "left_topic": args.left_topic,
        "right_topic": args.right_topic,
        "available_topics": available_topics,
        "frames": int(n),
        "duration_s": float(time_s[-1] - time_s[0]) if n else 0.0,
        "rate_hz": float(args.rate_hz) if args.rate_hz > 0 else None,
        "timestamp_source": args.timestamp_source,
        "time_zero": args.time_zero,
        "left_source_frames": int(len(left.time_s)),
        "right_source_frames": int(len(right.time_s)),
        "left_frame_ids": list(left.frame_ids),
        "right_frame_ids": list(right.frame_ids),
        "left_time_range_s": [float(left.time_s[0]), float(left.time_s[-1])],
        "right_time_range_s": [float(right.time_s[0]), float(right.time_s[-1])],
        "output": str(args.out),
        "csv_output": str(args.csv_out) if args.csv_out else None,
        "source_frame": args.source_frame,
        "source_transform": source_transform_summary,
        "alignment": alignment_summary,
        "home_delta": make_home_delta_summary(arrays, args.config),
    }
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.summary_out}")
    else:
        print(json.dumps({k: summary[k] for k in ("frames", "duration_s", "left_source_frames", "right_source_frames")}))


def load_scene_config(path: Path | None):
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from umi.config import load_config

    return load_config(path)


def make_home_delta_summary(arrays: dict[str, np.ndarray], config_path: Path | None) -> dict[str, object]:
    config = load_scene_config(config_path)
    time_s = np.asarray(arrays["time"], dtype=float)
    if len(time_s) == 0:
        return {"config": str(config_path) if config_path else None, "frames": 0}
    left_home = np.asarray(config.left_home_m, dtype=float)
    right_home = np.asarray(config.right_home_m, dtype=float)

    def sample_summary(side: str, index: int, home: np.ndarray) -> dict[str, object]:
        pos = np.asarray(arrays[f"{side}_pos"][index], dtype=float)
        delta = pos - home
        return {
            "index": int(index),
            "time_s": float(time_s[index]),
            "pos_m": pos.tolist(),
            "home_m": home.tolist(),
            "delta_m": delta.tolist(),
            "delta_mm": (delta * 1000.0).tolist(),
            "error_m": float(np.linalg.norm(delta)),
            "error_mm": float(np.linalg.norm(delta) * 1000.0),
            "xy_error_m": float(np.linalg.norm(delta[:2])),
            "xy_error_mm": float(np.linalg.norm(delta[:2]) * 1000.0),
        }

    final_index = len(time_s) - 1
    return {
        "config": str(config_path) if config_path else None,
        "frames": int(len(time_s)),
        "left_home_m": left_home.tolist(),
        "right_home_m": right_home.tolist(),
        "left_start": sample_summary("left", 0, left_home),
        "right_start": sample_summary("right", 0, right_home),
        "left_final": sample_summary("left", final_index, left_home),
        "right_final": sample_summary("right", final_index, right_home),
    }


def source_to_tcp_transform(args: argparse.Namespace) -> tuple[np.ndarray, dict[str, object]]:
    camera_T_tcp = matrix_arg_or_default(args.camera_tcp_matrix, DEFAULT_CAMERA_T_TCP)
    camera_T_imu = matrix_arg_or_default(args.camera_imu_matrix, DEFAULT_CAMERA_T_IMU)
    if args.source_frame == "camera":
        source_T_tcp = camera_T_tcp
        mode = "world_T_tcp = world_T_camera @ camera_T_tcp"
    elif args.source_frame == "imu":
        source_T_tcp = np.linalg.inv(camera_T_imu) @ camera_T_tcp
        mode = "world_T_tcp = world_T_imu @ inv(camera_T_imu) @ camera_T_tcp"
    else:
        raise ValueError(f"Unexpected source frame: {args.source_frame}")
    return source_T_tcp, {
        "mode": mode,
        "source_frame": args.source_frame,
        "camera_T_tcp": camera_T_tcp.tolist(),
        "camera_T_imu": camera_T_imu.tolist(),
        "source_T_tcp": source_T_tcp.tolist(),
    }


def matrix_arg_or_default(values: list[float] | None, default: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float).reshape(4, 4) if values is not None else np.asarray(default, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got {matrix.shape}")
    if not np.allclose(matrix[3], np.asarray((0.0, 0.0, 0.0, 1.0)), atol=1e-9):
        raise ValueError(f"Expected homogeneous matrix last row [0, 0, 0, 1], got {matrix[3]}")
    return matrix


def apply_pose_transform(
    pos: np.ndarray,
    quat_wxyz: np.ndarray,
    source_T_tcp: np.ndarray,
    *,
    orientation_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    rot = source_T_tcp[:3, :3]
    trans = source_T_tcp[:3, 3]
    out_pos = np.asarray(pos, dtype=float) + rotate_vectors(quat_wxyz, np.tile(trans, (len(pos), 1)))
    if orientation_mode == "keep":
        out_quat = normalize_quat(np.asarray(quat_wxyz, dtype=float))
    elif orientation_mode == "transform":
        source_quat_tcp = rotmat_to_quat_wxyz(rot)
        out_quat = normalize_quat(quat_multiply(quat_wxyz, np.tile(source_quat_tcp, (len(quat_wxyz), 1))))
    else:
        raise ValueError(f"Unsupported orientation mode: {orientation_mode}")
    return out_pos, out_quat


def align_initial_pose_to_config(
    left_pos: np.ndarray,
    right_pos: np.ndarray,
    left_quat: np.ndarray,
    right_quat: np.ndarray,
    *,
    side: str,
    left_target: np.ndarray,
    right_target: np.ndarray,
    left_target_quat: np.ndarray,
    right_target_quat: np.ndarray,
    config_path: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    if side == "both":
        left_global = global_transform_from_initial_pose(
            np.asarray(left_pos[0], dtype=float),
            normalize_quat(np.asarray(left_quat[0], dtype=float)),
            np.asarray(left_target, dtype=float),
            normalize_quat(np.asarray(left_target_quat, dtype=float)),
        )
        right_global = global_transform_from_initial_pose(
            np.asarray(right_pos[0], dtype=float),
            normalize_quat(np.asarray(right_quat[0], dtype=float)),
            np.asarray(right_target, dtype=float),
            normalize_quat(np.asarray(right_target_quat, dtype=float)),
        )
        aligned_left_pos, aligned_left_quat = apply_global_pose_transform(left_pos, left_quat, left_global)
        aligned_right_pos, aligned_right_quat = apply_global_pose_transform(right_pos, right_quat, right_global)
        left_residual = aligned_left_pos[0] - np.asarray(left_target, dtype=float)
        right_residual = aligned_right_pos[0] - np.asarray(right_target, dtype=float)
        left_quat_error = quat_angle_error_rad(normalize_quat(left_target_quat), aligned_left_quat[0])
        right_quat_error = quat_angle_error_rad(normalize_quat(right_target_quat), aligned_right_quat[0])
        return (
            aligned_left_pos,
            aligned_right_pos,
            aligned_left_quat,
            aligned_right_quat,
            {
                "mode": "per_arm_global_se3_from_initial_tcp_pose",
                "formula": "T_arm_global = T_arm_config_init @ inv(T_arm_vio_init)",
                "config": str(config_path) if config_path else None,
                "side": side,
                "T_global": None,
                "left_T_global": left_global.tolist(),
                "right_T_global": right_global.tolist(),
                "left_T_vio_init": pose_to_transform(left_pos[0], left_quat[0]).tolist(),
                "right_T_vio_init": pose_to_transform(right_pos[0], right_quat[0]).tolist(),
                "left_T_config_init": pose_to_transform(left_target, left_target_quat).tolist(),
                "right_T_config_init": pose_to_transform(right_target, right_target_quat).tolist(),
                "left_start_after_m": aligned_left_pos[0].tolist(),
                "right_start_after_m": aligned_right_pos[0].tolist(),
                "left_start_quat_after_wxyz": aligned_left_quat[0].tolist(),
                "right_start_quat_after_wxyz": aligned_right_quat[0].tolist(),
                "left_start_residual_m": left_residual.tolist(),
                "right_start_residual_m": right_residual.tolist(),
                "left_start_error_m": float(np.linalg.norm(left_residual)),
                "right_start_error_m": float(np.linalg.norm(right_residual)),
                "left_quat_error_rad": float(left_quat_error),
                "right_quat_error_rad": float(right_quat_error),
                "left_quat_error_deg": float(np.degrees(left_quat_error)),
                "right_quat_error_deg": float(np.degrees(right_quat_error)),
            },
        )

    if side == "left":
        source_pos = np.asarray(left_pos[0], dtype=float)
        source_quat = normalize_quat(np.asarray(left_quat[0], dtype=float))
        target_pos = np.asarray(left_target, dtype=float)
        target_quat = normalize_quat(np.asarray(left_target_quat, dtype=float))
    elif side == "right":
        source_pos = np.asarray(right_pos[0], dtype=float)
        source_quat = normalize_quat(np.asarray(right_quat[0], dtype=float))
        target_pos = np.asarray(right_target, dtype=float)
        target_quat = normalize_quat(np.asarray(right_target_quat, dtype=float))
    else:
        raise ValueError(f"Unsupported alignment side: {side}")

    source_init = pose_to_transform(source_pos, source_quat)
    target_init = pose_to_transform(target_pos, target_quat)
    global_transform = global_transform_from_initial_pose(source_pos, source_quat, target_pos, target_quat)
    aligned_left_pos, aligned_left_quat = apply_global_pose_transform(left_pos, left_quat, global_transform)
    aligned_right_pos, aligned_right_quat = apply_global_pose_transform(right_pos, right_quat, global_transform)

    selected_pos = aligned_left_pos[0] if side == "left" else aligned_right_pos[0]
    selected_quat = aligned_left_quat[0] if side == "left" else aligned_right_quat[0]
    selected_pos_residual = selected_pos - target_pos
    selected_quat_error = quat_angle_error_rad(target_quat, selected_quat)
    return (
        aligned_left_pos,
        aligned_right_pos,
        aligned_left_quat,
        aligned_right_quat,
        {
            "mode": "global_se3_from_initial_tcp_pose",
            "formula": "T_global = T_config_init @ inv(T_vio_init)",
            "config": str(config_path) if config_path else None,
            "side": side,
            "T_global": global_transform.tolist(),
            "T_vio_init": source_init.tolist(),
            "T_config_init": target_init.tolist(),
            "source_init_pos_m": source_pos.tolist(),
            "source_init_quat_wxyz": source_quat.tolist(),
            "target_init_pos_m": target_pos.tolist(),
            "target_init_quat_wxyz": target_quat.tolist(),
            "left_start_after_m": aligned_left_pos[0].tolist(),
            "right_start_after_m": aligned_right_pos[0].tolist(),
            "left_start_quat_after_wxyz": aligned_left_quat[0].tolist(),
            "right_start_quat_after_wxyz": aligned_right_quat[0].tolist(),
            "selected_start_residual_m": selected_pos_residual.tolist(),
            "selected_start_error_m": float(np.linalg.norm(selected_pos_residual)),
            "selected_quat_error_rad": float(selected_quat_error),
            "selected_quat_error_deg": float(np.degrees(selected_quat_error)),
        },
    )


def align_frame_to_config_starts(
    left_pos: np.ndarray,
    right_pos: np.ndarray,
    left_quat: np.ndarray,
    right_quat: np.ndarray,
    *,
    left_target: np.ndarray,
    right_target: np.ndarray,
    config_path: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    left_start = np.asarray(left_pos[0], dtype=float)
    right_start = np.asarray(right_pos[0], dtype=float)
    source_delta_xy = right_start[:2] - left_start[:2]
    target_delta_xy = right_target[:2] - left_target[:2]
    source_norm = float(np.linalg.norm(source_delta_xy))
    target_norm = float(np.linalg.norm(target_delta_xy))
    if source_norm < 1e-9 or target_norm < 1e-9:
        raise SystemExit("Cannot align frame from starts: left/right start points are too close.")

    yaw_rad = signed_angle_xy(source_delta_xy, target_delta_xy)
    rot = yaw_rotation_matrix(yaw_rad)
    source_mid = 0.5 * (left_start + right_start)
    target_mid = 0.5 * (left_target + right_target)
    scale = target_norm / source_norm
    translation = target_mid - scale * (rot @ source_mid)
    yaw_quat = yaw_to_quat_wxyz(yaw_rad)

    aligned_left_pos = apply_position_transform(left_pos, rot, translation, scale=scale)
    aligned_right_pos = apply_position_transform(right_pos, rot, translation, scale=scale)
    aligned_left_quat = normalize_quat(quat_multiply(np.tile(yaw_quat, (len(left_quat), 1)), left_quat))
    aligned_right_quat = normalize_quat(quat_multiply(np.tile(yaw_quat, (len(right_quat), 1)), right_quat))

    left_residual = aligned_left_pos[0] - left_target
    right_residual = aligned_right_pos[0] - right_target
    return (
        aligned_left_pos,
        aligned_right_pos,
        aligned_left_quat,
        aligned_right_quat,
        {
            "mode": "shared_yaw_uniform_scale_translation_from_initial_left_right_pair",
            "config": str(config_path) if config_path else None,
            "scale": float(scale),
            "scale_source": "initial_left_right_xy_distance",
            "yaw_rad": float(yaw_rad),
            "yaw_deg": float(np.degrees(yaw_rad)),
            "translation_m": translation.tolist(),
            "left_target_m": left_target.tolist(),
            "right_target_m": right_target.tolist(),
            "left_start_before_m": left_start.tolist(),
            "right_start_before_m": right_start.tolist(),
            "left_start_after_m": aligned_left_pos[0].tolist(),
            "right_start_after_m": aligned_right_pos[0].tolist(),
            "left_start_residual_m": left_residual.tolist(),
            "right_start_residual_m": right_residual.tolist(),
            "left_start_error_m": float(np.linalg.norm(left_residual)),
            "right_start_error_m": float(np.linalg.norm(right_residual)),
            "source_start_distance_m": source_norm,
            "target_start_distance_m": target_norm,
        },
    )


def pose_to_transform(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = quat_to_rotmat_wxyz(quat_wxyz)
    transform[:3, 3] = np.asarray(pos, dtype=float)
    return transform


def global_transform_from_initial_pose(
    source_pos: np.ndarray,
    source_quat: np.ndarray,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
) -> np.ndarray:
    return pose_to_transform(target_pos, target_quat) @ np.linalg.inv(pose_to_transform(source_pos, source_quat))


def apply_global_pose_transform(
    pos: np.ndarray,
    quat_wxyz: np.ndarray,
    transform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rot = np.asarray(transform[:3, :3], dtype=float)
    trans = np.asarray(transform[:3, 3], dtype=float)
    out_pos = np.asarray(pos, dtype=float) @ rot.T + trans[None]
    global_quat = rotmat_to_quat_wxyz(rot)
    out_quat = normalize_quat(quat_multiply(np.tile(global_quat, (len(quat_wxyz), 1)), quat_wxyz))
    return out_pos, out_quat


def signed_angle_xy(source: np.ndarray, target: np.ndarray) -> float:
    sx, sy = np.asarray(source, dtype=float)
    tx, ty = np.asarray(target, dtype=float)
    cross_z = sx * ty - sy * tx
    dot = sx * tx + sy * ty
    return float(np.arctan2(cross_z, dot))


def yaw_rotation_matrix(yaw_rad: float) -> np.ndarray:
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))
    return np.asarray(
        (
            (c, -s, 0.0),
            (s, c, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=float,
    )


def apply_position_transform(
    pos: np.ndarray,
    rot: np.ndarray,
    translation: np.ndarray,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    return scale * (np.asarray(pos, dtype=float) @ rot.T) + translation[None]


def quat_to_rotmat_wxyz(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = normalize_quat(np.asarray(quat, dtype=float))
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=float,
    )


def yaw_to_quat_wxyz(yaw_rad: float) -> np.ndarray:
    half = yaw_rad * 0.5
    return np.asarray((np.cos(half), 0.0, 0.0, np.sin(half)), dtype=float)


def rotate_vectors(quat_wxyz: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    quat = normalize_quat(np.asarray(quat_wxyz, dtype=float))
    vectors = np.asarray(vectors, dtype=float)
    vector_quat = np.concatenate((np.zeros((len(vectors), 1), dtype=float), vectors), axis=1)
    return quat_multiply(quat_multiply(quat, vector_quat), quat_conjugate(quat))[:, 1:]


def quat_conjugate(quat: np.ndarray) -> np.ndarray:
    out = np.asarray(quat, dtype=float).copy()
    out[..., 1:] *= -1.0
    return out


def quat_angle_error_rad(target: np.ndarray, actual: np.ndarray) -> float:
    delta = normalize_quat(quat_multiply(quat_conjugate(normalize_quat(target)), normalize_quat(actual)))
    if delta[0] < 0.0:
        delta = -delta
    sin_half = float(np.linalg.norm(delta[1:]))
    return float(2.0 * np.arctan2(sin_half, max(float(delta[0]), 1e-12)))


def rotmat_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=float)
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (rot[2, 1] - rot[1, 2]) / s
        qy = (rot[0, 2] - rot[2, 0]) / s
        qz = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        qw = (rot[2, 1] - rot[1, 2]) / s
        qx = 0.25 * s
        qy = (rot[0, 1] + rot[1, 0]) / s
        qz = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        qw = (rot[0, 2] - rot[2, 0]) / s
        qx = (rot[0, 1] + rot[1, 0]) / s
        qy = 0.25 * s
        qz = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        qw = (rot[1, 0] - rot[0, 1]) / s
        qx = (rot[0, 2] + rot[2, 0]) / s
        qy = (rot[1, 2] + rot[2, 1]) / s
        qz = 0.25 * s
    return normalize_quat(np.asarray((qw, qx, qy, qz), dtype=float))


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


def read_bag_pose_series(
    bag: Path,
    *,
    left_topic: str,
    right_topic: str,
    timestamp_source: str,
    store: str,
) -> tuple[PoseSeries, PoseSeries, list[dict[str, str]]]:
    try:
        from rosbags.rosbag2 import Reader
        from rosbags.typesys import Stores, get_typestore
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency 'rosbags'. Install it with: python3 -m pip install rosbags"
        ) from exc

    if not bag.is_dir():
        raise SystemExit(f"ROS 2 bag path must be a directory containing metadata.yaml: {bag}")

    store_attr = store.upper()
    try:
        typestore = get_typestore(getattr(Stores, store_attr))
    except AttributeError as exc:
        raise SystemExit(f"Unsupported rosbags store: {store}") from exc

    wanted = {left_topic: "left", right_topic: "right"}
    raw: dict[str, list[tuple[float, np.ndarray, np.ndarray, str]]] = {"left": [], "right": []}
    available_topics: list[dict[str, str]] = []

    with Reader(bag) as reader:
        by_topic = {connection.topic: connection for connection in reader.connections}
        available_topics = [
            {"topic": connection.topic, "type": connection.msgtype}
            for connection in reader.connections
        ]
        missing = [topic for topic in wanted if topic not in by_topic]
        if missing:
            topics = "\n".join(f"  {item['topic']}  ({item['type']})" for item in available_topics)
            raise SystemExit(
                "Missing required topic(s): "
                + ", ".join(missing)
                + "\nAvailable topics:\n"
                + topics
            )
        connections = [by_topic[left_topic], by_topic[right_topic]]
        for connection, bag_time_ns, data in reader.messages(connections=connections):
            msg = typestore.deserialize_cdr(data, connection.msgtype)
            stamp_s, pos, quat_wxyz, frame_id = extract_pose_sample(
                msg,
                msgtype=connection.msgtype,
                bag_time_ns=bag_time_ns,
                timestamp_source=timestamp_source,
            )
            raw[wanted[connection.topic]].append((stamp_s, pos, quat_wxyz, frame_id))

    return (
        finalize_series(raw["left"], left_topic),
        finalize_series(raw["right"], right_topic),
        available_topics,
    )


def extract_pose_sample(
    msg: object,
    *,
    msgtype: str,
    bag_time_ns: int,
    timestamp_source: str,
) -> tuple[float, np.ndarray, np.ndarray, str]:
    if msgtype == "nav_msgs/msg/Path":
        poses = getattr(msg, "poses", None)
        if not poses:
            raise ValueError("Encountered nav_msgs/msg/Path with no poses.")
        pose_stamped = poses[-1]
    elif msgtype == "geometry_msgs/msg/PoseStamped":
        pose_stamped = msg
    else:
        raise ValueError(f"Unsupported pose topic type: {msgtype}")

    if timestamp_source == "header":
        stamp = getattr(getattr(pose_stamped, "header", None), "stamp", None)
        if stamp is None:
            stamp = getattr(getattr(msg, "header", None), "stamp", None)
        stamp_s = stamp_to_sec(stamp) if stamp is not None else bag_time_ns * 1e-9
    else:
        stamp_s = bag_time_ns * 1e-9

    pose = pose_stamped.pose
    frame_id = str(getattr(getattr(pose_stamped, "header", None), "frame_id", ""))
    position = pose.position
    orientation = pose.orientation
    pos = np.asarray((position.x, position.y, position.z), dtype=float)
    quat_wxyz = normalize_quat(np.asarray((orientation.w, orientation.x, orientation.y, orientation.z), dtype=float))
    return float(stamp_s), pos, quat_wxyz, frame_id


def stamp_to_sec(stamp: object) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def finalize_series(samples: list[tuple[float, np.ndarray, np.ndarray, str]], topic: str) -> PoseSeries:
    if not samples:
        raise SystemExit(f"No pose samples read from topic: {topic}")
    samples.sort(key=lambda item: item[0])
    deduped: list[tuple[float, np.ndarray, np.ndarray, str]] = []
    for sample in samples:
        if deduped and abs(sample[0] - deduped[-1][0]) < 1e-12:
            deduped[-1] = sample
        else:
            deduped.append(sample)
    time_s = np.asarray([item[0] for item in deduped], dtype=float)
    pos = np.stack([item[1] for item in deduped], axis=0)
    quat = normalize_quat(np.stack([item[2] for item in deduped], axis=0))
    frame_ids = tuple(sorted({item[3] for item in deduped}))
    return PoseSeries(time_s=time_s, pos_m=pos, quat_wxyz=quat, frame_ids=frame_ids)


def make_time_grid(left_time: np.ndarray, right_time: np.ndarray, *, rate_hz: float) -> np.ndarray:
    start = max(float(left_time[0]), float(right_time[0]))
    end = min(float(left_time[-1]), float(right_time[-1]))
    if end <= start:
        raise SystemExit(
            f"Left/right topics do not overlap in time: left={left_time[0]}..{left_time[-1]}, "
            f"right={right_time[0]}..{right_time[-1]}"
        )
    if rate_hz > 0.0:
        dt = 1.0 / rate_hz
        count = int(np.floor((end - start) / dt)) + 1
        grid = start + np.arange(count, dtype=float) * dt
        if grid[-1] < end - 0.5 * dt:
            grid = np.append(grid, end)
        return grid
    merged = np.unique(np.concatenate((left_time, right_time)))
    return merged[(merged >= start) & (merged <= end)]


def interp_position(source_time: np.ndarray, values: np.ndarray, target_time: np.ndarray) -> np.ndarray:
    if len(source_time) == 1:
        return np.tile(values[0], (len(target_time), 1))
    cols = [np.interp(target_time, source_time, values[:, col]) for col in range(values.shape[1])]
    return np.stack(cols, axis=1)


def interp_quat(source_time: np.ndarray, values: np.ndarray, target_time: np.ndarray) -> np.ndarray:
    values = normalize_quat(values)
    if len(source_time) == 1:
        return np.tile(values[0], (len(target_time), 1))
    indices = np.searchsorted(source_time, target_time, side="right") - 1
    indices = np.clip(indices, 0, len(source_time) - 2)
    t0 = source_time[indices]
    t1 = source_time[indices + 1]
    alpha = ((target_time - t0) / np.maximum(t1 - t0, 1e-12))[:, None]
    q0 = values[indices]
    q1 = values[indices + 1].copy()
    flip = np.sum(q0 * q1, axis=1) < 0.0
    q1[flip] *= -1.0
    return normalize_quat(q0 * (1.0 - alpha) + q1 * alpha)


def normalize_quat(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=float)
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-12, 1.0, norm)
    return quat / norm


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
    fieldnames.extend(f"left_j{i}" for i in range(1, 8))
    fieldnames.extend(f"right_j{i}" for i in range(1, 8))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(len(arrays["time"])):
            row = {
                "t": float(arrays["time"][i]),
                "left_x": float(arrays["left_pos"][i, 0]),
                "left_y": float(arrays["left_pos"][i, 1]),
                "left_z": float(arrays["left_pos"][i, 2]),
                "left_qw": float(arrays["left_quat_wxyz"][i, 0]),
                "left_qx": float(arrays["left_quat_wxyz"][i, 1]),
                "left_qy": float(arrays["left_quat_wxyz"][i, 2]),
                "left_qz": float(arrays["left_quat_wxyz"][i, 3]),
                "left_gripper": float(arrays["left_gripper"][i]),
                "right_x": float(arrays["right_pos"][i, 0]),
                "right_y": float(arrays["right_pos"][i, 1]),
                "right_z": float(arrays["right_pos"][i, 2]),
                "right_qw": float(arrays["right_quat_wxyz"][i, 0]),
                "right_qx": float(arrays["right_quat_wxyz"][i, 1]),
                "right_qy": float(arrays["right_quat_wxyz"][i, 2]),
                "right_qz": float(arrays["right_quat_wxyz"][i, 3]),
                "right_gripper": float(arrays["right_gripper"][i]),
            }
            for joint_index in range(7):
                row[f"left_j{joint_index + 1}"] = float(arrays["left_arm_qpos"][i, joint_index])
                row[f"right_j{joint_index + 1}"] = float(arrays["right_arm_qpos"][i, joint_index])
            writer.writerow(row)


if __name__ == "__main__":
    main()
