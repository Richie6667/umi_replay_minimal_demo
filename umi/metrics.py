from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import SceneConfig


@dataclass(frozen=True)
class TargetPose:
    pos_m: tuple[float, float, float]
    yaw_rad: float = 0.0


def quat_wxyz_to_yaw(quat: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in quat]
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def expected_targets(config: SceneConfig, experiment: str) -> dict[str, TargetPose]:
    side = config.block_size_cm * 0.01

    def center(name: str, layers: int = 0) -> tuple[float, float, float]:
        return config.block(name).center_m(z_layers=layers)

    def top_of(name: str) -> tuple[float, float, float]:
        x, y, _ = center(name)
        return (x, y, side * 1.5)

    if experiment == "large_1":
        return {
            "A": TargetPose(top_of("C")),
            "B": TargetPose(top_of("D")),
            "C": TargetPose(center("C")),
            "D": TargetPose(center("D")),
        }
    if experiment == "large_2":
        return {
            "A": TargetPose(top_of("C"), math.pi * 0.5),
            "B": TargetPose(top_of("D"), -math.pi * 0.5),
            "C": TargetPose(center("C")),
            "D": TargetPose(center("D")),
        }
    if experiment == "large_3":
        return {
            "A": TargetPose(top_of("D")),
            "B": TargetPose(top_of("C")),
            "C": TargetPose(center("C")),
            "D": TargetPose(center("D")),
        }

    fine = {
        "fine_a_up": ("A", (0.0, 0.01, 0.0)),
        "fine_c_left": ("C", (-0.01, 0.0, 0.0)),
        "fine_b_down": ("B", (0.0, -0.01, 0.0)),
        "fine_d_right": ("D", (0.01, 0.0, 0.0)),
    }
    if experiment in fine:
        name, delta = fine[experiment]
        base = np.asarray(center(name), dtype=float)
        return {name: TargetPose(tuple(base + np.asarray(delta)))}
    raise ValueError(f"Unknown experiment: {experiment}")


def compute_errors(
    actual: dict[str, tuple[np.ndarray, np.ndarray]],
    targets: dict[str, TargetPose],
) -> dict[str, dict[str, float | list[float]]]:
    out: dict[str, dict[str, float | list[float]]] = {}
    for name, target in targets.items():
        pos, quat = actual[name]
        expected = np.asarray(target.pos_m, dtype=float)
        delta = np.asarray(pos, dtype=float) - expected
        yaw = quat_wxyz_to_yaw(np.asarray(quat, dtype=float))
        yaw_err = wrap_angle(yaw - target.yaw_rad)
        out[name] = {
            "actual_pos_m": [float(v) for v in pos],
            "expected_pos_m": [float(v) for v in expected],
            "delta_m": [float(v) for v in delta],
            "xy_error_m": float(np.linalg.norm(delta[:2])),
            "z_error_m": float(delta[2]),
            "yaw_actual_rad": float(yaw),
            "yaw_expected_rad": float(target.yaw_rad),
            "yaw_error_rad": float(yaw_err),
            "yaw_error_deg": float(math.degrees(yaw_err)),
        }
    return out
