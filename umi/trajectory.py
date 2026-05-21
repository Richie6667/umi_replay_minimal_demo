from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import SceneConfig


@dataclass(frozen=True)
class AttachEvent:
    start_s: float
    end_s: float
    arm: str
    block: str
    offset_m: tuple[float, float, float]


@dataclass
class Trajectory:
    time_s: np.ndarray
    left_pos_m: np.ndarray
    left_quat_wxyz: np.ndarray
    left_gripper: np.ndarray
    right_pos_m: np.ndarray
    right_quat_wxyz: np.ndarray
    right_gripper: np.ndarray
    left_arm_qpos: np.ndarray
    right_arm_qpos: np.ndarray

    def __len__(self) -> int:
        return int(self.time_s.shape[0])


def _identity_quat(n: int) -> np.ndarray:
    quat = np.zeros((n, 4), dtype=float)
    quat[:, 0] = 1.0
    return quat


def _unit_scale(units: str) -> float:
    if units == "m":
        return 1.0
    if units == "cm":
        return 0.01
    if units == "mm":
        return 0.001
    raise ValueError(f"Unsupported units: {units}")


def load_trajectory(path: str | Path, units: str = "m") -> Trajectory:
    path = Path(path)
    if path.suffix.lower() == ".npz":
        return _load_npz(path, units)
    if path.suffix.lower() == ".csv":
        return _load_csv(path, units)
    raise ValueError(f"Unsupported trajectory format: {path.suffix}")


def _load_npz(path: Path, units: str) -> Trajectory:
    data = np.load(path)
    scale = _unit_scale(units)
    time_s = np.asarray(data["time"], dtype=float)
    n = len(time_s)

    def pos(key: str, fallback: tuple[float, float, float]) -> np.ndarray:
        if key in data:
            return np.asarray(data[key], dtype=float) * scale
        return np.tile(np.asarray(fallback, dtype=float), (n, 1))

    def quat(key: str) -> np.ndarray:
        if key in data:
            return normalize_quat(np.asarray(data[key], dtype=float))
        return _identity_quat(n)

    def grip(key: str) -> np.ndarray:
        if key in data:
            return np.asarray(data[key], dtype=float)
        return np.zeros(n, dtype=float)

    def arm_qpos(key: str) -> np.ndarray:
        if key in data:
            return np.asarray(data[key], dtype=float)
        return np.zeros((n, 7), dtype=float)

    return Trajectory(
        time_s=time_s,
        left_pos_m=pos("left_pos", (0.0, 0.0, 0.1)),
        left_quat_wxyz=quat("left_quat_wxyz"),
        left_gripper=grip("left_gripper"),
        right_pos_m=pos("right_pos", (0.0, 0.0, 0.1)),
        right_quat_wxyz=quat("right_quat_wxyz"),
        right_gripper=grip("right_gripper"),
        left_arm_qpos=arm_qpos("left_arm_qpos"),
        right_arm_qpos=arm_qpos("right_arm_qpos"),
    )


def _load_csv(path: Path, units: str) -> Trajectory:
    scale = _unit_scale(units)
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty trajectory CSV: {path}")
    n = len(rows)

    def col(name: str, default: float = 0.0) -> np.ndarray:
        return np.asarray([float(row.get(name, default) or default) for row in rows], dtype=float)

    time_s = col("t")
    if not np.any(time_s):
        time_s = col("time")

    def side_pos(side: str) -> np.ndarray:
        return np.stack([col(f"{side}_{axis}") for axis in ("x", "y", "z")], axis=1) * scale

    def side_quat(side: str) -> np.ndarray:
        quat = np.stack(
            [
                col(f"{side}_qw", 1.0),
                col(f"{side}_qx", 0.0),
                col(f"{side}_qy", 0.0),
                col(f"{side}_qz", 0.0),
            ],
            axis=1,
        )
        return normalize_quat(quat)

    def side_arm_qpos(side: str) -> np.ndarray:
        names = [f"{side}_j{i}" for i in range(1, 8)]
        if all(name in rows[0] for name in names):
            return np.stack([col(name) for name in names], axis=1)
        alt_names = [f"{side}_joint{i}" for i in range(1, 8)]
        if all(name in rows[0] for name in alt_names):
            return np.stack([col(name) for name in alt_names], axis=1)
        return np.zeros((n, 7), dtype=float)

    return Trajectory(
        time_s=time_s,
        left_pos_m=side_pos("left"),
        left_quat_wxyz=side_quat("left"),
        left_gripper=col("left_gripper"),
        right_pos_m=side_pos("right"),
        right_quat_wxyz=side_quat("right"),
        right_gripper=col("right_gripper"),
        left_arm_qpos=side_arm_qpos("left"),
        right_arm_qpos=side_arm_qpos("right"),
    )


def load_events(path: str | Path | None, config: SceneConfig) -> list[AttachEvent]:
    if path is None:
        return []
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    default_offset = config.tcp_to_block_center_m
    events = []
    for item in raw:
        events.append(
            AttachEvent(
                start_s=float(item["start_s"]),
                end_s=float(item["end_s"]),
                arm=str(item["arm"]),
                block=str(item["block"]),
                offset_m=tuple(item.get("offset_m", default_offset)),
            )
        )
    return events


def save_events(events: list[AttachEvent], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump([asdict(event) for event in events], handle, indent=2)
        handle.write("\n")


def save_trajectory_npz(traj: Trajectory, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        time=traj.time_s,
        left_pos=traj.left_pos_m,
        left_quat_wxyz=traj.left_quat_wxyz,
        left_gripper=traj.left_gripper,
        left_arm_qpos=traj.left_arm_qpos,
        right_pos=traj.right_pos_m,
        right_quat_wxyz=traj.right_quat_wxyz,
        right_gripper=traj.right_gripper,
        right_arm_qpos=traj.right_arm_qpos,
    )


def normalize_quat(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=float)
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-12, 1.0, norm)
    return quat / norm


def yaw_to_quat_wxyz(yaw_rad: float) -> tuple[float, float, float, float]:
    half = yaw_rad * 0.5
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def slerp_yaw(yaw0: float, yaw1: float, alpha: np.ndarray) -> np.ndarray:
    yaw = yaw0 + (yaw1 - yaw0) * alpha
    return np.asarray([yaw_to_quat_wxyz(float(v)) for v in yaw], dtype=float)


def transform_camera_to_tcp(
    world_T_camera: np.ndarray,
    camera_T_tcp: np.ndarray,
) -> np.ndarray:
    """Convert camera poses to TCP poses.

    Both inputs use 4x4 homogeneous transforms. Batched camera input is accepted
    as (N, 4, 4). The convention is world_T_tcp = world_T_camera @ camera_T_tcp.
    """
    world_T_camera = np.asarray(world_T_camera, dtype=float)
    camera_T_tcp = np.asarray(camera_T_tcp, dtype=float)
    return world_T_camera @ camera_T_tcp


def make_mock_experiment(
    config: SceneConfig,
    experiment: str,
    physical_grasp: bool = False,
) -> tuple[Trajectory, list[AttachEvent]]:
    fps = config.fps
    duration = {
        "large_1": 30.0,
        "large_2": 15.0,
        "large_3": 45.0,
        "fine_a_up": 10.0,
        "fine_c_left": 10.0,
        "fine_b_down": 10.0,
        "fine_d_right": 10.0,
    }.get(experiment)
    if duration is None:
        raise ValueError(f"Unknown experiment: {experiment}")
    t = np.arange(0.0, duration + 0.5 / fps, 1.0 / fps)
    n = len(t)
    left_pos = np.tile(np.asarray(config.left_home_m, dtype=float), (n, 1))
    right_pos = np.tile(np.asarray(config.right_home_m, dtype=float), (n, 1))
    left_quat = _identity_quat(n)
    right_quat = _identity_quat(n)
    # UMI gripper v3 uses ctrl=1 open and ctrl=0 closed.
    left_grip = np.ones(n)
    right_grip = np.ones(n)
    left_arm_qpos = _mock_arm_qpos(t, side="left")
    right_arm_qpos = _mock_arm_qpos(t, side="right")
    events: list[AttachEvent] = []

    def block_tcp(name: str, layers: int = 0) -> np.ndarray:
        center = np.asarray(config.block(name).center_m(z_layers=layers), dtype=float)
        return center - np.asarray(config.tcp_to_block_center_m, dtype=float)

    def segment(arr: np.ndarray, start_s: float, end_s: float, p0: np.ndarray, p1: np.ndarray) -> None:
        mask = (t >= start_s) & (t <= end_s)
        if not np.any(mask):
            return
        alpha = (t[mask] - start_s) / max(end_s - start_s, 1e-9)
        arr[mask] = p0[None] * (1.0 - alpha[:, None]) + p1[None] * alpha[:, None]
        arr[t > end_s] = p1

    def smooth_segment(arr: np.ndarray, start_s: float, end_s: float, p0: np.ndarray, p1: np.ndarray) -> None:
        mask = (t >= start_s) & (t <= end_s)
        if not np.any(mask):
            return
        alpha = (t[mask] - start_s) / max(end_s - start_s, 1e-9)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        arr[mask] = p0[None] * (1.0 - alpha[:, None]) + p1[None] * alpha[:, None]
        arr[t > end_s] = p1

    def grip_segment(arr: np.ndarray, start_s: float, end_s: float, v0: float, v1: float) -> None:
        mask = (t >= start_s) & (t <= end_s)
        if not np.any(mask):
            return
        alpha = (t[mask] - start_s) / max(end_s - start_s, 1e-9)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        arr[mask] = v0 * (1.0 - alpha) + v1 * alpha
        arr[t > end_s] = v1

    if physical_grasp:
        common = dict(
            config=config,
            t=t,
            left_pos=left_pos,
            right_pos=right_pos,
            left_quat=left_quat,
            right_quat=right_quat,
            left_grip=left_grip,
            right_grip=right_grip,
            left_arm_qpos=left_arm_qpos,
            right_arm_qpos=right_arm_qpos,
            smooth_segment=smooth_segment,
            grip_segment=grip_segment,
        )
        if experiment == "large_1":
            return _make_physical_large_1(**common)
        if experiment == "large_2":
            return _make_physical_large_2(**common)
        if experiment == "large_3":
            return _make_physical_large_3(**common)
        return _make_physical_fine(experiment=experiment, **common)

    if experiment == "large_1":
        segment(left_pos, 0.0, 5.0, left_pos[0], block_tcp("A"))
        segment(left_pos, 5.0, 24.0, block_tcp("A"), block_tcp("C", layers=1))
        segment(left_pos, 24.0, duration, block_tcp("C", layers=1), np.asarray(config.left_home_m))
        segment(right_pos, 0.0, 5.0, right_pos[0], block_tcp("B"))
        segment(right_pos, 5.0, 24.0, block_tcp("B"), block_tcp("D", layers=1))
        segment(right_pos, 24.0, duration, block_tcp("D", layers=1), np.asarray(config.right_home_m))
        events = [
            AttachEvent(5.0, 24.0, "left", "A", config.tcp_to_block_center_m),
            AttachEvent(5.0, 24.0, "right", "B", config.tcp_to_block_center_m),
        ]
        left_grip[(t >= 5.0) & (t <= 24.0)] = 0.0
        right_grip[(t >= 5.0) & (t <= 24.0)] = 0.0
    elif experiment == "large_2":
        segment(left_pos, 0.0, 2.0, left_pos[0], block_tcp("C", layers=1))
        segment(left_pos, 2.0, 12.0, block_tcp("C", layers=1), block_tcp("C", layers=1))
        segment(left_pos, 12.0, duration, block_tcp("C", layers=1), np.asarray(config.left_home_m))
        segment(right_pos, 0.0, 2.0, right_pos[0], block_tcp("D", layers=1))
        segment(right_pos, 2.0, 12.0, block_tcp("D", layers=1), block_tcp("D", layers=1))
        segment(right_pos, 12.0, duration, block_tcp("D", layers=1), np.asarray(config.right_home_m))
        rot_mask = (t >= 2.0) & (t <= 12.0)
        alpha = (t[rot_mask] - 2.0) / 10.0
        left_quat[rot_mask] = slerp_yaw(0.0, math.pi * 0.5, alpha)
        right_quat[rot_mask] = slerp_yaw(0.0, -math.pi * 0.5, alpha)
        left_quat[t > 12.0] = yaw_to_quat_wxyz(math.pi * 0.5)
        right_quat[t > 12.0] = yaw_to_quat_wxyz(-math.pi * 0.5)
        events = [
            AttachEvent(2.0, 12.0, "left", "A", config.tcp_to_block_center_m),
            AttachEvent(2.0, 12.0, "right", "B", config.tcp_to_block_center_m),
        ]
        left_grip[(t >= 2.0) & (t <= 12.0)] = 0.0
        right_grip[(t >= 2.0) & (t <= 12.0)] = 0.0
    elif experiment == "large_3":
        segment(left_pos, 0.0, 8.0, left_pos[0], block_tcp("A"))
        segment(left_pos, 8.0, 34.0, block_tcp("A"), block_tcp("D", layers=1))
        segment(left_pos, 34.0, duration, block_tcp("D", layers=1), np.asarray(config.left_home_m))
        segment(right_pos, 0.0, 8.0, right_pos[0], block_tcp("B"))
        segment(right_pos, 8.0, 34.0, block_tcp("B"), block_tcp("C", layers=1))
        segment(right_pos, 34.0, duration, block_tcp("C", layers=1), np.asarray(config.right_home_m))
        events = [
            AttachEvent(8.0, 34.0, "left", "A", config.tcp_to_block_center_m),
            AttachEvent(8.0, 34.0, "right", "B", config.tcp_to_block_center_m),
        ]
        left_grip[(t >= 8.0) & (t <= 34.0)] = 0.0
        right_grip[(t >= 8.0) & (t <= 34.0)] = 0.0
    else:
        fine_map = {
            "fine_a_up": ("A", np.array([0.0, 0.01, 0.0])),
            "fine_c_left": ("C", np.array([-0.01, 0.0, 0.0])),
            "fine_b_down": ("B", np.array([0.0, -0.01, 0.0])),
            "fine_d_right": ("D", np.array([0.01, 0.0, 0.0])),
        }
        block_name, delta = fine_map[experiment]
        start = block_tcp(block_name)
        end = start + delta
        segment(right_pos, 0.0, 2.0, right_pos[0], start)
        segment(right_pos, 2.0, 8.0, start, end)
        segment(right_pos, 8.0, duration, end, np.asarray(config.right_home_m))
        events = [AttachEvent(2.0, 8.0, "right", block_name, config.tcp_to_block_center_m)]
        right_grip[(t >= 2.0) & (t <= 8.0)] = 0.0

    return (
        Trajectory(
            t,
            left_pos,
            normalize_quat(left_quat),
            left_grip,
            right_pos,
            normalize_quat(right_quat),
            right_grip,
            left_arm_qpos,
            right_arm_qpos,
        ),
        events,
    )


def _make_physical_large_1(
    config: SceneConfig,
    t: np.ndarray,
    left_pos: np.ndarray,
    right_pos: np.ndarray,
    left_quat: np.ndarray,
    right_quat: np.ndarray,
    left_grip: np.ndarray,
    right_grip: np.ndarray,
    left_arm_qpos: np.ndarray,
    right_arm_qpos: np.ndarray,
    smooth_segment,
    grip_segment,
) -> tuple[Trajectory, list[AttachEvent]]:
    approach = np.array([-0.070, 0.0, 0.0], dtype=float)
    carry_clearance = np.array([0.0, 0.0, 0.070], dtype=float)
    release_clearance = np.array([0.0, 0.0, 0.010], dtype=float)
    # UMI gripper ctrl=0 is fully closed. A 3 cm cube should be grasped at an
    # intermediate aperture; closing to 0 sweeps the linkage through the cube.
    block_grip = 0.245
    grasp_mid_offset = np.array([0.0028, 0.0, 0.0], dtype=float)

    def block_center(name: str, layers: int = 0) -> np.ndarray:
        return np.asarray(config.block(name).center_m(z_layers=layers), dtype=float)

    left_a = block_center("A") + grasp_mid_offset
    left_a_pre = left_a + approach
    left_a_lift = left_a + carry_clearance
    left_c_top = block_center("C", layers=1) + grasp_mid_offset
    left_c_hover = left_c_top + carry_clearance
    left_c_release = left_c_top + release_clearance
    left_c_retract = left_c_release + approach
    right_b = block_center("B") + grasp_mid_offset
    right_b_pre = right_b + approach
    right_b_lift = right_b + carry_clearance
    right_d_top = block_center("D", layers=1) + grasp_mid_offset
    right_d_hover = right_d_top + carry_clearance
    right_d_release = right_d_top + release_clearance
    right_d_retract = right_d_release + approach

    smooth_segment(left_pos, 0.0, 3.0, left_pos[0], left_a_pre)
    smooth_segment(left_pos, 3.0, 5.0, left_a_pre, left_a)
    smooth_segment(left_pos, 10.0, 12.0, left_a, left_a_lift)
    smooth_segment(left_pos, 12.0, 18.0, left_a_lift, left_c_hover)
    smooth_segment(left_pos, 18.0, 21.0, left_c_hover, left_c_release)
    smooth_segment(left_pos, 22.0, 24.0, left_c_release, left_c_retract)
    smooth_segment(left_pos, 24.0, 30.0, left_c_retract, np.asarray(config.left_home_m, dtype=float))

    smooth_segment(right_pos, 0.0, 3.0, right_pos[0], right_b_pre)
    smooth_segment(right_pos, 3.0, 5.0, right_b_pre, right_b)
    smooth_segment(right_pos, 10.0, 12.0, right_b, right_b_lift)
    smooth_segment(right_pos, 12.0, 18.0, right_b_lift, right_d_hover)
    smooth_segment(right_pos, 18.0, 21.0, right_d_hover, right_d_release)
    smooth_segment(right_pos, 22.0, 24.0, right_d_release, right_d_retract)
    smooth_segment(right_pos, 24.0, 30.0, right_d_retract, np.asarray(config.right_home_m, dtype=float))

    grip_segment(left_grip, 5.0, 10.0, 1.0, block_grip)
    grip_segment(left_grip, 21.0, 22.0, block_grip, 1.0)
    grip_segment(right_grip, 5.0, 10.0, 1.0, block_grip)
    grip_segment(right_grip, 21.0, 22.0, block_grip, 1.0)

    return (
        Trajectory(
            t,
            left_pos,
            normalize_quat(left_quat),
            left_grip,
            right_pos,
            normalize_quat(right_quat),
            right_grip,
            left_arm_qpos,
            right_arm_qpos,
        ),
        [],
    )


def _make_physical_large_2(
    config: SceneConfig,
    t: np.ndarray,
    left_pos: np.ndarray,
    right_pos: np.ndarray,
    left_quat: np.ndarray,
    right_quat: np.ndarray,
    left_grip: np.ndarray,
    right_grip: np.ndarray,
    left_arm_qpos: np.ndarray,
    right_arm_qpos: np.ndarray,
    smooth_segment,
    grip_segment,
) -> tuple[Trajectory, list[AttachEvent]]:
    approach = np.array([-0.060, 0.0, 0.0], dtype=float)
    block_grip = 0.245
    grasp_mid_offset = np.array([0.0028, 0.0, 0.0], dtype=float)

    def block_center(name: str, layers: int = 0) -> np.ndarray:
        return np.asarray(config.block(name).center_m(z_layers=layers), dtype=float)

    left_a_on_c = block_center("C", layers=1) + grasp_mid_offset
    right_b_on_d = block_center("D", layers=1) + grasp_mid_offset
    left_pre = left_a_on_c + approach
    right_pre = right_b_on_d + approach
    left_retract = left_a_on_c + approach
    right_retract = right_b_on_d + approach

    smooth_segment(left_pos, 0.0, 1.5, left_pos[0], left_pre)
    smooth_segment(left_pos, 1.5, 2.5, left_pre, left_a_on_c)
    smooth_segment(left_pos, 12.0, 13.0, left_a_on_c, left_retract)
    smooth_segment(left_pos, 13.0, 15.0, left_retract, np.asarray(config.left_home_m, dtype=float))

    smooth_segment(right_pos, 0.0, 1.5, right_pos[0], right_pre)
    smooth_segment(right_pos, 1.5, 2.5, right_pre, right_b_on_d)
    smooth_segment(right_pos, 12.0, 13.0, right_b_on_d, right_retract)
    smooth_segment(right_pos, 13.0, 15.0, right_retract, np.asarray(config.right_home_m, dtype=float))

    grip_segment(left_grip, 2.5, 5.0, 1.0, block_grip)
    grip_segment(right_grip, 2.5, 5.0, 1.0, block_grip)
    grip_segment(left_grip, 11.0, 12.0, block_grip, 1.0)
    grip_segment(right_grip, 11.0, 12.0, block_grip, 1.0)

    yaw_mask = (t >= 5.0) & (t <= 11.0)
    alpha = (t[yaw_mask] - 5.0) / 6.0
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    left_quat[yaw_mask] = slerp_yaw(0.0, math.pi * 0.5, alpha)
    right_quat[yaw_mask] = slerp_yaw(0.0, -math.pi * 0.5, alpha)
    left_quat[t > 11.0] = yaw_to_quat_wxyz(math.pi * 0.5)
    right_quat[t > 11.0] = yaw_to_quat_wxyz(-math.pi * 0.5)
    reset_mask = (t >= 13.0) & (t <= 15.0)
    reset_alpha = (t[reset_mask] - 13.0) / 2.0
    reset_alpha = reset_alpha * reset_alpha * (3.0 - 2.0 * reset_alpha)
    left_quat[reset_mask] = slerp_yaw(math.pi * 0.5, 0.0, reset_alpha)
    right_quat[reset_mask] = slerp_yaw(-math.pi * 0.5, 0.0, reset_alpha)

    return (
        Trajectory(
            t,
            left_pos,
            normalize_quat(left_quat),
            left_grip,
            right_pos,
            normalize_quat(right_quat),
            right_grip,
            left_arm_qpos,
            right_arm_qpos,
        ),
        [],
    )


def _make_physical_large_3(
    config: SceneConfig,
    t: np.ndarray,
    left_pos: np.ndarray,
    right_pos: np.ndarray,
    left_quat: np.ndarray,
    right_quat: np.ndarray,
    left_grip: np.ndarray,
    right_grip: np.ndarray,
    left_arm_qpos: np.ndarray,
    right_arm_qpos: np.ndarray,
    smooth_segment,
    grip_segment,
) -> tuple[Trajectory, list[AttachEvent]]:
    approach = np.array([-0.070, 0.0, 0.0], dtype=float)
    left_carry_clearance = np.array([0.0, 0.0, 0.085], dtype=float)
    right_carry_clearance = np.array([0.0, 0.0, 0.120], dtype=float)
    release_clearance = np.array([0.0, 0.0, 0.010], dtype=float)
    block_grip = 0.245
    grasp_mid_offset = np.array([0.0028, 0.0, 0.0], dtype=float)

    def block_center(name: str, layers: int = 0) -> np.ndarray:
        return np.asarray(config.block(name).center_m(z_layers=layers), dtype=float)

    left_a = block_center("A") + grasp_mid_offset
    left_a_pre = left_a + approach
    left_a_lift = left_a + left_carry_clearance
    left_d_top = block_center("D", layers=1) + grasp_mid_offset
    left_d_hover = left_d_top + left_carry_clearance
    left_d_release = left_d_top + release_clearance
    left_d_retract = left_d_release + approach

    right_b = block_center("B") + grasp_mid_offset
    right_b_pre = right_b + approach
    right_b_lift = right_b + right_carry_clearance
    right_c_top = block_center("C", layers=1) + grasp_mid_offset
    right_c_hover = right_c_top + right_carry_clearance
    right_c_release = right_c_top + release_clearance
    right_c_retract = right_c_release + approach

    smooth_segment(left_pos, 0.0, 5.0, left_pos[0], left_a_pre)
    smooth_segment(left_pos, 5.0, 8.0, left_a_pre, left_a)
    smooth_segment(left_pos, 13.0, 16.0, left_a, left_a_lift)
    smooth_segment(left_pos, 16.0, 31.0, left_a_lift, left_d_hover)
    smooth_segment(left_pos, 31.0, 36.0, left_d_hover, left_d_release)
    smooth_segment(left_pos, 37.0, 40.0, left_d_release, left_d_retract)
    smooth_segment(left_pos, 40.0, 45.0, left_d_retract, np.asarray(config.left_home_m, dtype=float))

    smooth_segment(right_pos, 0.0, 5.0, right_pos[0], right_b_pre)
    smooth_segment(right_pos, 5.0, 8.0, right_b_pre, right_b)
    smooth_segment(right_pos, 13.0, 16.0, right_b, right_b_lift)
    smooth_segment(right_pos, 16.0, 31.0, right_b_lift, right_c_hover)
    smooth_segment(right_pos, 31.0, 36.0, right_c_hover, right_c_release)
    smooth_segment(right_pos, 37.0, 40.0, right_c_release, right_c_retract)
    smooth_segment(right_pos, 40.0, 45.0, right_c_retract, np.asarray(config.right_home_m, dtype=float))

    grip_segment(left_grip, 8.0, 13.0, 1.0, block_grip)
    grip_segment(right_grip, 8.0, 13.0, 1.0, block_grip)
    grip_segment(left_grip, 36.0, 37.0, block_grip, 1.0)
    grip_segment(right_grip, 36.0, 37.0, block_grip, 1.0)

    return (
        Trajectory(
            t,
            left_pos,
            normalize_quat(left_quat),
            left_grip,
            right_pos,
            normalize_quat(right_quat),
            right_grip,
            left_arm_qpos,
            right_arm_qpos,
        ),
        [],
    )


def _make_physical_fine(
    experiment: str,
    config: SceneConfig,
    t: np.ndarray,
    left_pos: np.ndarray,
    right_pos: np.ndarray,
    left_quat: np.ndarray,
    right_quat: np.ndarray,
    left_grip: np.ndarray,
    right_grip: np.ndarray,
    left_arm_qpos: np.ndarray,
    right_arm_qpos: np.ndarray,
    smooth_segment,
    grip_segment,
) -> tuple[Trajectory, list[AttachEvent]]:
    fine_map = {
        "fine_a_up": ("A", np.array([0.0, 0.01, 0.0], dtype=float)),
        "fine_c_left": ("C", np.array([-0.01, 0.0, 0.0], dtype=float)),
        "fine_b_down": ("B", np.array([0.0, -0.01, 0.0], dtype=float)),
        "fine_d_right": ("D", np.array([0.01, 0.0, 0.0], dtype=float)),
    }
    if experiment not in fine_map:
        raise ValueError(f"Unknown experiment: {experiment}")
    block_name, delta = fine_map[experiment]
    approach = np.array([-0.060, 0.0, 0.0], dtype=float)
    block_grip = 0.245
    grasp_mid_offset = np.array([0.0028, 0.0, 0.0], dtype=float)
    start = np.asarray(config.block(block_name).center_m(), dtype=float) + grasp_mid_offset
    end = start + delta
    start_pre = start + approach
    end_retract = end + approach

    smooth_segment(right_pos, 0.0, 1.5, right_pos[0], start_pre)
    smooth_segment(right_pos, 1.5, 2.5, start_pre, start)
    smooth_segment(right_pos, 4.0, 6.5, start, end)
    smooth_segment(right_pos, 7.5, 8.5, end, end_retract)
    smooth_segment(right_pos, 8.5, 10.0, end_retract, np.asarray(config.right_home_m, dtype=float))

    grip_segment(right_grip, 2.5, 4.0, 1.0, block_grip)
    grip_segment(right_grip, 6.5, 7.5, block_grip, 1.0)

    return (
        Trajectory(
            t,
            left_pos,
            normalize_quat(left_quat),
            left_grip,
            right_pos,
            normalize_quat(right_quat),
            right_grip,
            left_arm_qpos,
            right_arm_qpos,
        ),
        [],
    )


def _mock_arm_qpos(time_s: np.ndarray, side: str) -> np.ndarray:
    sign = -1.0 if side == "left" else 1.0
    q = np.zeros((len(time_s), 7), dtype=float)
    phase = np.linspace(0.0, 1.0, len(time_s))
    q[:, 0] = sign * (0.35 + 0.08 * np.sin(2.0 * np.pi * phase))
    q[:, 1] = -0.75 + 0.10 * np.sin(2.0 * np.pi * phase + 0.7)
    q[:, 2] = sign * 0.25 + 0.10 * np.sin(2.0 * np.pi * phase + 1.4)
    q[:, 3] = -1.20 + 0.08 * np.sin(2.0 * np.pi * phase + 2.0)
    q[:, 4] = sign * 0.15 + 0.06 * np.sin(2.0 * np.pi * phase + 2.8)
    q[:, 5] = 0.20 * np.sin(2.0 * np.pi * phase + 3.4)
    q[:, 6] = sign * 0.10
    return q
