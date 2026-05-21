from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


CM = 0.01


@dataclass(frozen=True)
class BlockSpec:
    name: str
    lower_left_cm: tuple[float, float]
    size_cm: float = 3.0

    def center_m(self, z_layers: int = 0) -> tuple[float, float, float]:
        """Block center in scene frame: +X front, +Y left, +Z up.

        lower_left_cm keeps the original paper-grid readings: (right_cm,
        front_cm). Positive paper right becomes negative scene Y.
        """
        side_m = self.size_cm * CM
        right_cm = self.lower_left_cm[0] + self.size_cm * 0.5
        front_cm = self.lower_left_cm[1] + self.size_cm * 0.5
        up_m = side_m * (0.5 + z_layers)
        return (front_cm * CM, -right_cm * CM, up_m)


@dataclass(frozen=True)
class BasePlateSpec:
    name: str
    measured_corner_cm: tuple[float, float]
    measured_corner: str
    size_cm: tuple[float, float, float] = (24.0, 18.0, 1.0)

    def center_m(self) -> tuple[float, float, float]:
        right, front = self.measured_corner_cm
        width_right, depth_front, thickness_up = self.size_cm
        if self.measured_corner == "right_lower":
            center_right = right - width_right * 0.5
            center_front = front + depth_front * 0.5
        elif self.measured_corner == "left_lower":
            center_right = right + width_right * 0.5
            center_front = front + depth_front * 0.5
        else:
            raise ValueError(f"Unsupported corner type: {self.measured_corner}")
        return (center_front * CM, -center_right * CM, thickness_up * 0.5 * CM)


@dataclass(frozen=True)
class SceneConfig:
    units: str = "m"
    fps: int = 30
    render_width: int = 640
    render_height: int = 480
    table_size_cm: tuple[float, float] = (130.0, 100.0)
    grid_min_cm: tuple[float, float] = (-60.0, -10.0)
    grid_max_cm: tuple[float, float] = (70.0, 95.0)
    block_size_cm: float = 3.0
    block_mass_kg: float = 0.03
    block_friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
    tcp_to_block_center_m: tuple[float, float, float] = (0.0, 0.0, -0.015)
    # Measured initial TCP positions in the experiment coordinate frame.
    # Source values were provided in mm:
    # left=(front=218.05, left=410, up=134.88),
    # right=(front=218.05, left=-410, up=134.88).
    left_home_m: tuple[float, float, float] = (0.21805, 0.410, 0.13488)
    right_home_m: tuple[float, float, float] = (0.21805, -0.410, 0.13488)
    include_p7_arms: bool = False
    p7_model_path: str = "umi/mjcf/p7_arm_with_g2p.xml"
    # The imported P7 MJCF has p7_mount at this worldbody offset. When attaching
    # it under an anchor body, subtract this offset so p7_mount lands on the
    # measured base plate.
    p7_internal_mount_offset_m: tuple[float, float, float] = (-0.25, 0.075, 0.10)
    left_arm_mount_m: tuple[float, float, float] | None = None
    right_arm_mount_m: tuple[float, float, float] | None = None
    left_arm_yaw_rad: float = 0.0
    right_arm_yaw_rad: float = 0.0
    include_virtual_grippers: bool = True
    virtual_gripper_model_path: str = "umi/umi_gripper_v3/mjcf/umi_gripper_v3_simp.xml"
    # The mocap body is the grasp/TCP point. This offset is the UMI gripper v3
    # grasp center in its base_link frame, from umi_gripper_v3/config.yaml.
    virtual_gripper_grasp_center_m: tuple[float, float, float] = (
        0.130320920,
        8.53175e-06,
        -6.849e-05,
    )
    # Rotate the UMI gripper so local +X approach points scene +X (front), and
    # local -Y jaw axis lies on scene +Y (left), not vertical.
    virtual_gripper_mount_quat_wxyz: tuple[float, float, float, float] = (
        0.0,
        1.0,
        0.0,
        0.0,
    )
    left_base: BasePlateSpec = field(
        default_factory=lambda: BasePlateSpec(
            name="left",
            measured_corner_cm=(-32.0, 0.0),
            measured_corner="right_lower",
        )
    )
    right_base: BasePlateSpec = field(
        default_factory=lambda: BasePlateSpec(
            name="right",
            measured_corner_cm=(32.0, 0.0),
            measured_corner="left_lower",
        )
    )
    blocks: tuple[BlockSpec, ...] = field(
        default_factory=lambda: (
            BlockSpec("A", (-35.0, 30.0)),
            BlockSpec("B", (15.0, 30.0)),
            BlockSpec("C", (-20.0, 65.0)),
            BlockSpec("D", (10.0, 60.0)),
        )
    )
    # Provided hand-eye matrix. Convention used by trajectory.py:
    # world_T_tcp = world_T_left_eye @ left_eye_T_tcp.
    left_eye_T_tcp: tuple[tuple[float, ...], ...] = (
        (0.0, -1.0, 0.0, 0.0275),
        (0.0, 0.0, -1.0, 0.036),
        (1.0, 0.0, 0.0, 0.05657),
        (0.0, 0.0, 0.0, 1.0),
    )

    def block(self, name: str) -> BlockSpec:
        for block in self.blocks:
            if block.name == name:
                return block
        raise KeyError(name)


def default_config() -> SceneConfig:
    return SceneConfig()


def _base_from_dict(data: dict[str, Any]) -> BasePlateSpec:
    return BasePlateSpec(
        name=data["name"],
        measured_corner_cm=tuple(data["measured_corner_cm"]),
        measured_corner=data["measured_corner"],
        size_cm=tuple(data.get("size_cm", (24.0, 18.0, 1.0))),
    )


def _block_from_dict(data: dict[str, Any]) -> BlockSpec:
    return BlockSpec(
        name=data["name"],
        lower_left_cm=tuple(data["lower_left_cm"]),
        size_cm=float(data.get("size_cm", 3.0)),
    )


def config_from_dict(data: dict[str, Any]) -> SceneConfig:
    base = default_config()
    merged = asdict(base)
    merged.update(data)
    merged["left_base"] = _base_from_dict(merged["left_base"])
    merged["right_base"] = _base_from_dict(merged["right_base"])
    merged["blocks"] = tuple(_block_from_dict(item) for item in merged["blocks"])
    for key in (
        "table_size_cm",
        "grid_min_cm",
        "grid_max_cm",
        "block_friction",
        "tcp_to_block_center_m",
        "left_home_m",
        "right_home_m",
        "p7_internal_mount_offset_m",
        "virtual_gripper_grasp_center_m",
        "virtual_gripper_mount_quat_wxyz",
    ):
        merged[key] = tuple(merged[key])
    for key in ("left_arm_mount_m", "right_arm_mount_m"):
        if merged[key] is not None:
            merged[key] = tuple(merged[key])
    merged["left_eye_T_tcp"] = tuple(tuple(row) for row in merged["left_eye_T_tcp"])
    return SceneConfig(**merged)


def load_config(path: str | Path | None) -> SceneConfig:
    if path is None:
        return default_config()
    with Path(path).open("r", encoding="utf-8") as handle:
        return config_from_dict(json.load(handle))


def save_config(config: SceneConfig, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2)
        handle.write("\n")
