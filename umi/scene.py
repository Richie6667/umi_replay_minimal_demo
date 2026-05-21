from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from .config import CM, SceneConfig


def _fmt(values: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{float(v):.8g}" for v in values)


def _add(parent: ET.Element, tag: str, **attrib: object) -> ET.Element:
    attrs = {key: str(value) for key, value in attrib.items() if value is not None}
    return ET.SubElement(parent, tag, attrs)


def _resolve_path(path_value: str, xml_dir: Path | None = None) -> str:
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = (Path(__file__).resolve().parent.parent / path).resolve()
    if xml_dir is not None:
        return os.path.relpath(path, xml_dir)
    return str(path)


def _resolve_model_path(config: SceneConfig, xml_dir: Path | None = None) -> str:
    return _resolve_path(config.p7_model_path, xml_dir)


def _resolve_virtual_gripper_model_path(config: SceneConfig, xml_dir: Path | None = None) -> str:
    return _resolve_path(config.virtual_gripper_model_path, xml_dir)


def _yaw_quat_wxyz(yaw: float) -> tuple[float, float, float, float]:
    half = yaw * 0.5
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _rotate_z(vec: tuple[float, float, float], yaw: float) -> tuple[float, float, float]:
    c = math.cos(yaw)
    s = math.sin(yaw)
    x, y, z = vec
    return (c * x - s * y, s * x + c * y, z)


def _quat_conjugate(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    return (q[0], -q[1], -q[2], -q[3])


def _quat_multiply(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_rotate(q: tuple[float, float, float, float], vec: tuple[float, float, float]) -> tuple[float, float, float]:
    qvec = (0.0, vec[0], vec[1], vec[2])
    out = _quat_multiply(_quat_multiply(q, qvec), _quat_conjugate(q))
    return (out[1], out[2], out[3])


def _indent_xml(element: ET.Element, level: int = 0) -> None:
    indent = "\n" + "  " * level
    child_indent = "\n" + "  " * (level + 1)
    children = list(element)
    if children:
        if not element.text or not element.text.strip():
            element.text = child_indent
        for child in children:
            _indent_xml(child, level + 1)
        if not children[-1].tail or not children[-1].tail.strip():
            children[-1].tail = indent
    if level and (not element.tail or not element.tail.strip()):
        element.tail = indent


def _add_grid(world: ET.Element, config: SceneConfig) -> None:
    min_right, min_front = config.grid_min_cm
    max_right, max_front = config.grid_max_cm
    up = 0.0005
    line_half_thickness = 0.00035
    major_rgba = "0.08 0.08 0.08 0.45"
    minor_rgba = "0.45 0.45 0.45 0.35"

    front_mid = (min_front + max_front) * 0.5 * CM
    front_half = (max_front - min_front) * 0.5 * CM
    for right_cm in range(math.floor(min_right), math.ceil(max_right) + 1):
        rgba = major_rgba if right_cm % 5 == 0 else minor_rgba
        _add(
            world,
            "geom",
            name=f"grid_y_{-right_cm}",
            type="box",
            pos=_fmt((front_mid, -right_cm * CM, up)),
            size=_fmt((front_half, line_half_thickness, line_half_thickness)),
            contype="0",
            conaffinity="0",
            rgba=rgba,
        )

    left_mid = -(min_right + max_right) * 0.5 * CM
    left_half = (max_right - min_right) * 0.5 * CM
    for front_cm in range(math.floor(min_front), math.ceil(max_front) + 1):
        rgba = major_rgba if front_cm % 5 == 0 else minor_rgba
        _add(
            world,
            "geom",
            name=f"grid_x_{front_cm}",
            type="box",
            pos=_fmt((front_cm * CM, left_mid, up + 0.0001)),
            size=_fmt((line_half_thickness, left_half, line_half_thickness)),
            contype="0",
            conaffinity="0",
            rgba=rgba,
        )


def _add_scene_axes(world: ET.Element) -> None:
    origin = (0.0, 0.0, 0.004)
    _add(
        world,
        "geom",
        name="axis_x_front",
        type="capsule",
        fromto=_fmt((*origin, 0.08, 0.0, origin[2])),
        size="0.003",
        contype="0",
        conaffinity="0",
        rgba="1 0 0 1",
    )
    _add(
        world,
        "geom",
        name="axis_y_left",
        type="capsule",
        fromto=_fmt((*origin, 0.0, 0.08, origin[2])),
        size="0.003",
        contype="0",
        conaffinity="0",
        rgba="0 0.8 0 1",
    )
    _add(
        world,
        "geom",
        name="axis_z_up",
        type="capsule",
        fromto=_fmt((*origin, 0.0, 0.0, 0.084)),
        size="0.003",
        contype="0",
        conaffinity="0",
        rgba="0 0.2 1 1",
    )


def _add_base_plate(world: ET.Element, config: SceneConfig, side: str) -> None:
    plate = config.left_base if side == "left" else config.right_base
    center = plate.center_m()
    width_left, depth_front, thickness_up = (value * CM * 0.5 for value in plate.size_cm)
    rgba = "0.15 0.25 0.95 0.35" if side == "left" else "0.95 0.25 0.15 0.35"
    body = _add(world, "body", name=f"{side}_base_plate", pos=_fmt(center))
    _add(
        body,
        "geom",
        name=f"{side}_base_plate_geom",
        type="box",
        size=_fmt((depth_front, width_left, thickness_up)),
        contype="0",
        conaffinity="0",
        rgba=rgba,
    )


def _add_tcp_target_body(world: ET.Element, config: SceneConfig, side: str, home: tuple[float, float, float]) -> None:
    rgba = "0.05 0.2 1 1" if side == "left" else "1 0.1 0.05 1"
    body = _add(
        world,
        "body",
        name=f"{side}_tcp_target",
        mocap="true",
        pos=_fmt(home),
        quat="1 0 0 0",
    )
    _add(body, "site", name=f"{side}_tcp_target_site", pos="0 0 0", size="0.010", rgba=rgba)
    _add(
        body,
        "geom",
        name=f"{side}_tcp_target_geom",
        type="sphere",
        pos="0 0 0",
        size="0.008",
        rgba=rgba,
        contype="0",
        conaffinity="0",
    )


def _add_virtual_gripper(world: ET.Element, config: SceneConfig, side: str, home: tuple[float, float, float]) -> None:
    rgba = "0.05 0.2 1 1" if side == "left" else "1 0.1 0.05 1"
    mount_quat = config.virtual_gripper_mount_quat_wxyz
    grasp_center = config.virtual_gripper_grasp_center_m
    rotated_grasp = _quat_rotate(mount_quat, grasp_center)
    mount_pos = tuple(home[i] - rotated_grasp[i] for i in range(3))
    control = _add(
        world,
        "body",
        name=f"{side}_virtual_gripper_control",
        pos=_fmt(mount_pos),
        quat="1 0 0 0",
    )
    _add(
        control,
        "inertial",
        pos="0 0 0",
        mass="0.001",
        diaginertia="1e-6 1e-6 1e-6",
    )
    _add(
        control,
        "joint",
        name=f"{side}_virtual_gripper_slide_x",
        type="slide",
        axis="1 0 0",
        limited="false",
        damping="3.0",
        armature="0.01",
    )
    _add(
        control,
        "joint",
        name=f"{side}_virtual_gripper_slide_y",
        type="slide",
        axis="0 1 0",
        limited="false",
        damping="3.0",
        armature="0.01",
    )
    _add(
        control,
        "joint",
        name=f"{side}_virtual_gripper_slide_z",
        type="slide",
        axis="0 0 1",
        limited="false",
        damping="3.0",
        armature="0.01",
    )
    body = _add(
        control,
        "body",
        name=f"{side}_virtual_gripper",
        pos="0 0 0",
        quat=_fmt(mount_quat),
    )
    _add(
        body,
        "joint",
        name=f"{side}_virtual_gripper_ball",
        type="ball",
        damping="0.8",
        armature="0.01",
    )
    _add(body, "attach", model="umi_gripper_v3", prefix=f"{side}_ug_")
    _add(
        body,
        "site",
        name=f"{side}_virtual_gripper_grasp_site",
        pos=_fmt(grasp_center),
        size="0.006",
        rgba=rgba,
    )
    _add(
        body,
        "geom",
        name=f"{side}_virtual_gripper_forward_axis",
        type="capsule",
        fromto="0 0 0 0.045 0 0",
        size="0.002",
        rgba=rgba,
        contype="0",
        conaffinity="0",
    )


def _add_virtual_gripper_actuators(actuator: ET.Element, side: str) -> None:
    for axis in ("x", "y", "z"):
        _add(
            actuator,
            "position",
            name=f"{side}_virtual_gripper_ctrl_{axis}",
            joint=f"{side}_virtual_gripper_slide_{axis}",
            kp="5000",
            kv="140",
            ctrllimited="true",
            ctrlrange="-1 1",
            forcelimited="true",
            forcerange="-50 50",
        )
    for axis, gear in (
        ("rx", "1 0 0"),
        ("ry", "0 1 0"),
        ("rz", "0 0 1"),
    ):
        _add(
            actuator,
            "position",
            name=f"{side}_virtual_gripper_ctrl_{axis}",
            joint=f"{side}_virtual_gripper_ball",
            gear=gear,
            kp="25",
            kv="6",
            ctrllimited="true",
            ctrlrange="-3.14159265 3.14159265",
            forcelimited="true",
            forcerange="-8 8",
        )


def _mount_position(config: SceneConfig, side: str) -> tuple[float, float, float]:
    explicit = config.left_arm_mount_m if side == "left" else config.right_arm_mount_m
    if explicit is not None:
        return explicit
    plate = config.left_base if side == "left" else config.right_base
    cx, cy, _ = plate.center_m()
    return (cx, cy, 0.01)


def _add_p7_arm(world: ET.Element, config: SceneConfig, side: str) -> None:
    desired_mount = _mount_position(config, side)
    yaw = config.left_arm_yaw_rad if side == "left" else config.right_arm_yaw_rad
    internal = _rotate_z(config.p7_internal_mount_offset_m, yaw)
    anchor_pos = tuple(desired_mount[i] - internal[i] for i in range(3))
    anchor = _add(
        world,
        "body",
        name=f"{side}_p7_anchor",
        pos=_fmt(anchor_pos),
        quat=_fmt(_yaw_quat_wxyz(yaw)),
    )
    _add(anchor, "attach", model="p7_arm", prefix=f"{side}_")


def _add_block(world: ET.Element, config: SceneConfig, name: str, rgba: str) -> None:
    block = config.block(name)
    side = block.size_cm * CM
    body = _add(world, "body", name=f"block_{name}", pos=_fmt(block.center_m()))
    _add(body, "freejoint", name=f"block_{name}_free")
    _add(
        body,
        "geom",
        name=f"block_{name}_geom",
        type="box",
        size=_fmt((side * 0.5, side * 0.5, side * 0.5)),
        mass=f"{config.block_mass_kg:.8g}",
        friction=_fmt((2.0, 0.02, 0.001)),
        contype="1",
        conaffinity="3",
        condim="4",
        solref="0.002 1",
        solimp="0.95 0.99 0.001",
        rgba=rgba,
    )
    _add(body, "site", name=f"block_{name}_center", pos="0 0 0", size="0.004", rgba="0 0 0 1")


def _add_block_alignment_marker(world: ET.Element, config: SceneConfig, name: str) -> None:
    block = config.block(name)
    right_cm, front_cm = block.lower_left_cm
    front = front_cm * CM
    left = -right_cm * CM
    up = 0.0025
    length = max(block.size_cm * CM * 1.45, 0.04)
    _add(
        world,
        "geom",
        name=f"block_{name}_lower_left_x_marker",
        type="capsule",
        fromto=_fmt((front - 0.006, left, up, front + length, left, up)),
        size="0.0018",
        contype="0",
        conaffinity="0",
        rgba="0.05 0.85 0.1 1",
    )
    _add(
        world,
        "geom",
        name=f"block_{name}_lower_left_y_marker",
        type="capsule",
        fromto=_fmt((front, left + 0.006, up, front, left - length, up)),
        size="0.0018",
        contype="0",
        conaffinity="0",
        rgba="0.05 0.85 0.1 1",
    )


def build_scene_xml(config: SceneConfig, xml_dir: str | Path | None = None) -> str:
    xml_dir_path = Path(xml_dir).resolve() if xml_dir is not None else None
    root = ET.Element("mujoco", {"model": "umi_calibration_replay"})
    _add(root, "compiler", angle="radian", autolimits="true")
    _add(
        root,
        "option",
        timestep="0.001",
        gravity="0 0 -9.81",
        integrator="implicitfast",
        solver="Newton",
        iterations="80",
        impratio="10",
    )
    _add(root, "statistic", center="0.45 0 0.05", extent="1.3")

    visual = _add(root, "visual")
    _add(visual, "global", offwidth=str(config.render_width), offheight=str(config.render_height))
    _add(visual, "quality", shadowsize="2048")

    asset = _add(root, "asset")
    _add(asset, "material", name="table_mat", rgba="0.86 0.86 0.82 1")
    if config.include_p7_arms:
        _add(asset, "model", name="p7_arm", file=_resolve_model_path(config, xml_dir_path))
    if config.include_virtual_grippers:
        _add(asset, "model", name="umi_gripper_v3", file=_resolve_virtual_gripper_model_path(config, xml_dir_path))

    world = _add(root, "worldbody")
    _add(world, "light", name="top", pos="0.45 0 1.6", dir="0 0 -1", directional="true")
    _add(world, "light", name="front", pos="-0.35 0 0.9", dir="1 0 -0.5")

    table_right = config.table_size_cm[0] * CM * 0.5
    table_front = config.table_size_cm[1] * CM * 0.5
    _add(
        world,
        "geom",
        name="table",
        type="box",
        pos=_fmt((0.45, 0.0, -0.012)),
        size=_fmt((table_front, table_right, 0.012)),
        material="table_mat",
        friction="1 0.005 0.0001",
    )
    _add_grid(world, config)
    _add_scene_axes(world)
    _add_base_plate(world, config, "left")
    _add_base_plate(world, config, "right")
    if config.include_p7_arms:
        _add_p7_arm(world, config, "left")
        _add_p7_arm(world, config, "right")
    _add_tcp_target_body(world, config, "left", config.left_home_m)
    _add_tcp_target_body(world, config, "right", config.right_home_m)
    if config.include_virtual_grippers:
        _add_virtual_gripper(world, config, "left", config.left_home_m)
        _add_virtual_gripper(world, config, "right", config.right_home_m)

    colors = {
        "A": "0.95 0.15 0.15 1",
        "B": "0.15 0.35 0.95 1",
        "C": "0.15 0.75 0.25 1",
        "D": "0.95 0.75 0.15 1",
    }
    for block in config.blocks:
        _add_block_alignment_marker(world, config, block.name)
        _add_block(world, config, block.name, colors.get(block.name, "0.7 0.7 0.7 1"))

    _add(
        world,
        "camera",
        name="overview",
        mode="fixed",
        pos="0.45 0 1.15",
        xyaxes="0 -1 0 1 0 0",
        fovy="38",
    )
    _add(
        world,
        "camera",
        name="front",
        mode="fixed",
        pos="-0.25 0 0.55",
        xyaxes="0 -1 0 0.617822 0 0.786318",
        fovy="45",
    )

    if config.include_virtual_grippers:
        actuator = _add(root, "actuator")
        _add_virtual_gripper_actuators(actuator, "left")
        _add_virtual_gripper_actuators(actuator, "right")

    _indent_xml(root)
    return ET.tostring(root, encoding="unicode")


def write_scene_xml(config: SceneConfig, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_scene_xml(config, xml_dir=out.parent), encoding="utf-8")
    return out
