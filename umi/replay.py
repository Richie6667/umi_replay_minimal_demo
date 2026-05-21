from __future__ import annotations

import argparse
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .config import default_config, load_config, save_config
from .metrics import compute_errors, expected_targets
from .scene import write_scene_xml
from .trajectory import (
    AttachEvent,
    Trajectory,
    load_events,
    load_trajectory,
    make_mock_experiment,
    save_events,
    save_trajectory_npz,
)


EXPERIMENTS = (
    "large_1",
    "large_2",
    "large_3",
    "fine_a_up",
    "fine_c_left",
    "fine_b_down",
    "fine_d_right",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay UMI TCP trajectories in a simplified MuJoCo scene.")
    parser.add_argument("--config", type=Path, help="Scene config JSON. Defaults to built-in measured values.")
    parser.add_argument("--write-default-config", type=Path, help="Write default config JSON and exit.")
    parser.add_argument("--experiment", choices=EXPERIMENTS, default="large_1")
    parser.add_argument("--trajectory", type=Path, help="CSV or NPZ TCP trajectory. If omitted, mock data is used.")
    parser.add_argument("--trajectory-units", choices=("m", "cm", "mm"), default="m")
    parser.add_argument("--events", type=Path, help="Attachment event JSON for real trajectory replay.")
    parser.add_argument("--out-dir", type=Path, default=Path("umi/out"))
    parser.add_argument("--xml-out", type=Path, help="MJCF output path. Defaults to <out-dir>/scene.xml.")
    parser.add_argument(
        "--simulate-xml-out",
        type=Path,
        help="MJCF path with initial/replay_final keyframes. Defaults to <out-dir>/<experiment>_simulate.xml.",
    )
    parser.add_argument(
        "--simulate-scene-xml-out",
        type=Path,
        help="Flattened MJCF path for MuJoCo simulate. Defaults to <out-dir>/scene_simulate.xml.",
    )
    parser.add_argument("--no-simulate-xml", action="store_true", help="Do not write the keyframed simulate MJCF.")
    parser.add_argument("--trace-out", type=Path, help="Optional NPZ MuJoCo state trace for external replay/debug.")
    parser.add_argument("--video", type=Path, help="MP4 output path. Defaults to <out-dir>/<experiment>_replay.mp4.")
    parser.add_argument("--no-video", action="store_true", help="Disable video recording.")
    parser.add_argument("--video-width", type=int, help="Override offscreen render width.")
    parser.add_argument("--video-height", type=int, help="Override offscreen render height.")
    parser.add_argument("--video-fps", type=int, help="Output video FPS. Defaults to scene FPS / render stride.")
    parser.add_argument("--render-stride", type=int, default=1, help="Record one video frame every N trajectory samples.")
    parser.add_argument("--max-video-frames", type=int, help="Stop recording video after this many frames; replay still completes.")
    parser.add_argument(
        "--mujoco-gl",
        choices=("osmesa", "egl", "glfw", "auto"),
        default="osmesa",
        help="MuJoCo render backend for video. Use auto to keep the existing MUJOCO_GL.",
    )
    parser.add_argument("--camera", default="overview")
    parser.add_argument("--dry-run", action="store_true", help="Only write config, scene XML, and mock event files.")
    parser.add_argument(
        "--physical-grasp",
        action="store_true",
        help="For mock data, use contact-only grasping instead of kinematic block attachments.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.write_default_config:
        save_config(default_config(), args.write_default_config)
        print(f"wrote {args.write_default_config}")
        return

    config = load_config(args.config)
    if args.video_width or args.video_height:
        config = replace(
            config,
            render_width=int(args.video_width or config.render_width),
            render_height=int(args.video_height or config.render_height),
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = args.xml_out or args.out_dir / "scene.xml"
    write_scene_xml(config, xml_path)

    if args.trajectory:
        traj = load_trajectory(args.trajectory, units=args.trajectory_units)
        events = load_events(args.events, config)
    else:
        traj, events = make_mock_experiment(config, args.experiment, physical_grasp=args.physical_grasp)
        save_events(events, args.out_dir / f"{args.experiment}_mock_events.json")
        save_trajectory_npz(traj, args.out_dir / f"{args.experiment}_mock_trajectory.npz")

    save_config(config, args.out_dir / "resolved_config.json")
    if args.dry_run:
        print(f"wrote {xml_path}")
        print(f"wrote {args.out_dir / 'resolved_config.json'}")
        return

    if args.no_video:
        video_path = None
    else:
        video_path = args.video or args.out_dir / f"{args.experiment}_replay.mp4"
    if args.no_simulate_xml:
        simulate_scene_xml_path = None
        simulate_xml_path = None
    else:
        simulate_scene_xml_path = args.simulate_scene_xml_out or args.out_dir / "scene_simulate.xml"
        simulate_xml_path = args.simulate_xml_out or args.out_dir / f"{args.experiment}_simulate.xml"
    if video_path is not None and args.mujoco_gl != "auto":
        os.environ["MUJOCO_GL"] = args.mujoco_gl

    run_replay(
        xml_path=xml_path,
        config=config,
        experiment=args.experiment,
        traj=traj,
        events=events,
        out_dir=args.out_dir,
        video_path=video_path,
        camera=args.camera,
        video_fps=args.video_fps,
        render_stride=args.render_stride,
        max_video_frames=args.max_video_frames,
        simulate_scene_xml_path=simulate_scene_xml_path,
        simulate_xml_path=simulate_xml_path,
        trace_path=args.trace_out,
        physical_grasp=args.physical_grasp,
    )


def run_replay(
    xml_path: Path,
    config,
    experiment: str,
    traj: Trajectory,
    events: list[AttachEvent],
    out_dir: Path,
    video_path: Path | None = None,
    camera: str = "overview",
    video_fps: int | None = None,
    render_stride: int = 1,
    max_video_frames: int | None = None,
    simulate_scene_xml_path: Path | None = None,
    simulate_xml_path: Path | None = None,
    trace_path: Path | None = None,
    physical_grasp: bool = False,
) -> dict[str, object]:
    if render_stride < 1:
        raise ValueError("--render-stride must be >= 1")
    if max_video_frames is not None and max_video_frames < 1:
        raise ValueError("--max-video-frames must be >= 1")

    try:
        import mujoco
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "mujoco is not installed in this Python environment. Install dependencies "
            "or rerun with --dry-run to only generate scene/config files."
        ) from exc

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    block_joints = _block_joint_addrs(mujoco, model)
    mocap_ids = _mocap_ids(mujoco, model)
    virtual_grippers = _virtual_gripper_joint_addrs(mujoco, model)
    grasp_proxies = _grasp_proxy_joint_addrs(mujoco, model)
    robot = _robot_name_cache(mujoco, model)
    _set_initial_blocks(data, block_joints, config, experiment)
    if len(traj):
        _set_tcp_mocap(data, mocap_ids, "left", traj.left_pos_m[0], traj.left_quat_wxyz[0])
        _set_tcp_mocap(data, mocap_ids, "right", traj.right_pos_m[0], traj.right_quat_wxyz[0])
        _set_virtual_grippers(data, virtual_grippers, traj, config, 0, write_state=True)
        _set_grasp_proxies(data, grasp_proxies, traj, 0, write_state=True)
        _apply_robot_targets(data, robot, traj, 0)
        if not physical_grasp:
            _apply_attachments(data, block_joints, traj, events, 0)
    mujoco.mj_forward(model, data)
    initial_state = _snapshot_state(data)
    sim_traj = _densify_trajectory_for_physics(traj, model) if physical_grasp else traj
    video_sample_stride = _video_sample_stride(traj, model, render_stride, physical_grasp)
    trace = _StateTrace() if trace_path is not None else None

    writer = None
    renderer = None
    video_frames_written = 0
    if video_path is not None:
        try:
            import imageio.v2 as imageio
        except ImportError:
            import imageio
        video_path.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=config.render_height, width=config.render_width)
        out_fps = int(video_fps or max(1, round(config.fps / render_stride)))
        writer = imageio.get_writer(str(video_path), fps=out_fps, codec="libx264")
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cam_id < 0:
            cam_id = 0
    else:
        cam_id = -1

    try:
        for i in range(len(sim_traj)):
            _set_tcp_mocap(data, mocap_ids, "left", sim_traj.left_pos_m[i], sim_traj.left_quat_wxyz[i])
            _set_tcp_mocap(data, mocap_ids, "right", sim_traj.right_pos_m[i], sim_traj.right_quat_wxyz[i])
            write_controlled_state = not physical_grasp
            _set_virtual_grippers(data, virtual_grippers, sim_traj, config, i, write_state=write_controlled_state)
            _set_grasp_proxies(data, grasp_proxies, sim_traj, i, write_state=write_controlled_state)
            _apply_robot_targets(data, robot, sim_traj, i)
            if not physical_grasp:
                _apply_attachments(data, block_joints, sim_traj, events, i)
                mujoco.mj_forward(model, data)
                mujoco.mj_step(model, data)
            else:
                step_count = _physics_steps_for_sample(model, sim_traj, i)
                for _ in range(step_count):
                    mujoco.mj_step(model, data)
            if trace is not None:
                trace.append(float(sim_traj.time_s[i]), data)
            should_record = (
                writer is not None
                and renderer is not None
                and i % video_sample_stride == 0
                and (max_video_frames is None or video_frames_written < max_video_frames)
            )
            if should_record:
                renderer.update_scene(data, camera=cam_id)
                writer.append_data(renderer.render())
                video_frames_written += 1
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    final_poses = _read_block_poses(data, block_joints)
    errors = compute_errors(final_poses, expected_targets(config, experiment))
    home_diagnostics = _trajectory_home_diagnostics(traj, config)
    if simulate_scene_xml_path is not None:
        _write_simulate_compatible_xml(mujoco, xml_path, simulate_scene_xml_path)
    if simulate_xml_path is not None:
        tmp_handle = tempfile.NamedTemporaryFile(
            prefix=".umi_keyframed_",
            suffix=".xml",
            dir=str(out_dir),
            delete=False,
        )
        keyframed_source = Path(tmp_handle.name)
        tmp_handle.close()
        try:
            _write_keyframed_scene_xml(
                xml_path,
                keyframed_source,
                {
                    "initial": initial_state,
                    "replay_final": _snapshot_state(data),
                },
            )
            _write_simulate_compatible_xml(mujoco, keyframed_source, simulate_xml_path)
        finally:
            keyframed_source.unlink(missing_ok=True)
    if trace_path is not None and trace is not None:
        trace.write(trace_path)
    summary = {
        "experiment": experiment,
        "frames": len(traj),
        "duration_s": float(traj.time_s[-1] - traj.time_s[0]) if len(traj) else 0.0,
        "events": [asdict(event) for event in events],
        "video": {
            "path": str(video_path) if video_path is not None else None,
            "frames": video_frames_written,
            "render_stride": render_stride,
            "fps": int(video_fps or max(1, round(config.fps / render_stride))) if video_path is not None else None,
            "width": config.render_width if video_path is not None else None,
            "height": config.render_height if video_path is not None else None,
        },
        "simulate_scene_xml": str(simulate_scene_xml_path) if simulate_scene_xml_path is not None else None,
        "simulate_xml": str(simulate_xml_path) if simulate_xml_path is not None else None,
        "trace": str(trace_path) if trace_path is not None else None,
        "trajectory_home_diagnostics": home_diagnostics,
        "errors": errors,
    }
    out_path = out_dir / f"{experiment}_metrics.json"
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(f"wrote {out_path}")
    if video_path is not None:
        print(f"wrote {video_path} ({video_frames_written} frames)")
    if simulate_scene_xml_path is not None:
        print(f"wrote {simulate_scene_xml_path}")
    if simulate_xml_path is not None:
        print(f"wrote {simulate_xml_path}")
    if trace_path is not None:
        print(f"wrote {trace_path}")
    return summary


def _trajectory_home_diagnostics(traj: Trajectory, config) -> list[dict[str, object]]:
    if not len(traj):
        return []
    last_index = len(traj) - 1
    return [
        _trajectory_home_point(traj, config, "left_home", "left", 0),
        _trajectory_home_point(traj, config, "right_home", "right", 0),
        _trajectory_home_point(traj, config, "left_final_home", "left", last_index),
        _trajectory_home_point(traj, config, "right_final_home", "right", last_index),
    ]


def _trajectory_home_point(
    traj: Trajectory,
    config,
    name: str,
    side: str,
    index: int,
) -> dict[str, object]:
    if side == "left":
        source_pos = np.asarray(traj.left_pos_m[index], dtype=float)
        source_quat = _unit_quat(traj.left_quat_wxyz[index])
        target_pos = np.asarray(config.left_home_m, dtype=float)
        target_quat = _unit_quat(traj.left_quat_wxyz[0])
    elif side == "right":
        source_pos = np.asarray(traj.right_pos_m[index], dtype=float)
        source_quat = _unit_quat(traj.right_quat_wxyz[index])
        target_pos = np.asarray(config.right_home_m, dtype=float)
        target_quat = _unit_quat(traj.right_quat_wxyz[0])
    else:
        raise ValueError(f"Unsupported side: {side}")

    delta = source_pos - target_pos
    quat_error_rad = _quat_angle_error_rad(source_quat, target_quat)
    return {
        "name": name,
        "side": side,
        "index": int(index),
        "time_s": float(traj.time_s[index]),
        "source_m": [float(v) for v in source_pos],
        "target_m": [float(v) for v in target_pos],
        "delta_m": [float(v) for v in delta],
        "delta_mm": [float(v) for v in delta * 1000.0],
        "error_m": float(np.linalg.norm(delta)),
        "error_mm": float(np.linalg.norm(delta) * 1000.0),
        "xy_error_m": float(np.linalg.norm(delta[:2])),
        "xy_error_mm": float(np.linalg.norm(delta[:2]) * 1000.0),
        "source_quat_wxyz": [float(v) for v in source_quat],
        "target_quat_wxyz": [float(v) for v in target_quat],
        "quat_error_rad": float(quat_error_rad),
        "quat_error_deg": float(np.degrees(quat_error_rad)),
    }


def _quat_angle_error_rad(source_quat: np.ndarray, target_quat: np.ndarray) -> float:
    relative = _quat_multiply(_quat_conjugate(_unit_quat(target_quat)), _unit_quat(source_quat))
    w = float(np.clip(abs(relative[0]), -1.0, 1.0))
    return float(2.0 * np.arccos(w))


class _StateTrace:
    def __init__(self) -> None:
        self.time_s: list[float] = []
        self.qpos: list[np.ndarray] = []
        self.ctrl: list[np.ndarray] = []
        self.mocap_pos: list[np.ndarray] = []
        self.mocap_quat: list[np.ndarray] = []

    def append(self, time_s: float, data) -> None:
        self.time_s.append(float(time_s))
        self.qpos.append(np.asarray(data.qpos, dtype=float).copy())
        self.ctrl.append(np.asarray(data.ctrl, dtype=float).copy())
        self.mocap_pos.append(np.asarray(data.mocap_pos, dtype=float).copy())
        self.mocap_quat.append(np.asarray(data.mocap_quat, dtype=float).copy())

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            time_s=np.asarray(self.time_s, dtype=float),
            qpos=np.asarray(self.qpos, dtype=float),
            ctrl=np.asarray(self.ctrl, dtype=float),
            mocap_pos=np.asarray(self.mocap_pos, dtype=float),
            mocap_quat=np.asarray(self.mocap_quat, dtype=float),
        )


def _snapshot_state(data) -> dict[str, np.ndarray]:
    return {
        "qpos": np.asarray(data.qpos, dtype=float).copy(),
        "ctrl": np.asarray(data.ctrl, dtype=float).copy(),
        "mocap_pos": np.asarray(data.mocap_pos, dtype=float).copy(),
        "mocap_quat": np.asarray(data.mocap_quat, dtype=float).copy(),
    }


def _fmt_flat(values: np.ndarray) -> str:
    return " ".join(f"{float(v):.10g}" for v in np.asarray(values, dtype=float).ravel())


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


def _write_keyframed_scene_xml(
    source_xml: Path,
    out_xml: Path,
    keyframes: dict[str, dict[str, np.ndarray]],
) -> None:
    tree = ET.parse(source_xml)
    root = tree.getroot()
    for existing in list(root.findall("keyframe")):
        root.remove(existing)
    keyframe = ET.SubElement(root, "keyframe")
    for name, state in keyframes.items():
        ET.SubElement(
            keyframe,
            "key",
            {
                "name": name,
                "qpos": _fmt_flat(state["qpos"]),
                "ctrl": _fmt_flat(state["ctrl"]),
                "mpos": _fmt_flat(state["mocap_pos"]),
                "mquat": _fmt_flat(state["mocap_quat"]),
            },
        )
    _indent_xml(root)
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_xml, encoding="unicode")


def _write_simulate_compatible_xml(mujoco, source_xml: Path, out_xml: Path) -> None:
    """Export a flattened MJCF that MuJoCo simulate 3.2 can open.

    The authored scene uses nested model attachments, which work in current
    MuJoCo Python but are not accepted by the system simulate 3.2 binary. Saving
    the compiled model expands attachments; then this function fixes mesh paths
    and a small light attribute schema difference introduced by mj_saveLastXML.
    """
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(source_xml))
    mujoco.mj_saveLastXML(str(out_xml), model)
    _fix_simulate_xml_compat(out_xml)


def _fix_simulate_xml_compat(xml_path: Path) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for mesh in root.findall(".//mesh"):
        mesh.attrib.pop("inertia", None)
        file_attr = mesh.get("file")
        if not file_attr:
            continue
        source = _resolve_exported_mesh_path(file_attr, xml_path.parent)
        if source is not None:
            mesh.set("file", os.path.relpath(source, xml_path.parent))
    for light in root.findall(".//light"):
        light_type = light.attrib.pop("type", None)
        if light_type == "directional":
            light.set("directional", "true")
    _indent_xml(root)
    tree.write(xml_path, encoding="unicode")


def _resolve_exported_mesh_path(file_attr: str, xml_dir: Path) -> Path | None:
    existing = (xml_dir / file_attr).resolve()
    if existing.is_file():
        return existing

    gsp_root = Path(__file__).resolve().parents[2]
    umi_root = Path(__file__).resolve().parent
    mjcf_root = umi_root / "mjcf"

    for candidate in (
        mjcf_root / "p7_arm" / file_attr,
        mjcf_root / "airbot_g2p" / file_attr,
    ):
        if candidate.is_file():
            return candidate

    marker = "p7_arm_xf9600_integrated_fix/meshes/"
    if marker in file_attr:
        tail = file_attr.split(marker, 1)[1]
        return gsp_root / "p7_arm_xf9600_integrated_fix" / "meshes" / tail
    marker = "mjcf/p7_arm/"
    if marker in file_attr:
        tail = file_attr.split(marker, 1)[1]
        return mjcf_root / "p7_arm" / tail
    marker = "mjcf/airbot_g2p/"
    if marker in file_attr:
        tail = file_attr.split(marker, 1)[1]
        return mjcf_root / "airbot_g2p" / tail

    gripper_mesh_root = umi_root / "umi_gripper_v3" / "mjcf" / "meshes" / "umi_gripper_v3"
    if file_attr.startswith("hulls/"):
        return gripper_mesh_root / file_attr
    marker = "umi_gripper_v3/mjcf/meshes/umi_gripper_v3/"
    if marker in file_attr:
        tail = file_attr.split(marker, 1)[1]
        return gripper_mesh_root / tail
    return None


def _block_joint_addrs(mujoco, model) -> dict[str, tuple[int, int]]:
    out = {}
    for name in ("A", "B", "C", "D"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"block_{name}_free")
        if jid < 0:
            raise KeyError(f"Missing block joint for {name}")
        out[name] = (int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]))
    return out


def _mocap_ids(mujoco, model) -> dict[str, int]:
    out = {}
    for side in ("left", "right"):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_tcp_target")
        if body_id < 0:
            raise KeyError(f"Missing mocap body for {side}")
        mocap_id = int(model.body_mocapid[body_id])
        if mocap_id < 0:
            raise KeyError(f"Body {side}_tcp_target is not mocap-enabled")
        out[side] = mocap_id
    return out


def _set_initial_blocks(data, block_joints: dict[str, tuple[int, int]], config, experiment: str) -> None:
    for block in config.blocks:
        adr, _ = block_joints[block.name]
        data.qpos[adr : adr + 3] = np.asarray(_initial_block_center(config, experiment, block.name), dtype=float)
        data.qpos[adr + 3 : adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])


def _initial_block_center(config, experiment: str, block_name: str) -> tuple[float, float, float]:
    if experiment == "large_2":
        if block_name == "A":
            return config.block("C").center_m(z_layers=1)
        if block_name == "B":
            return config.block("D").center_m(z_layers=1)
    return config.block(block_name).center_m()


def _set_tcp_mocap(data, mocap_ids: dict[str, int], side: str, pos: np.ndarray, quat: np.ndarray) -> None:
    mid = mocap_ids[side]
    data.mocap_pos[mid] = np.asarray(pos, dtype=float)
    data.mocap_quat[mid] = np.asarray(quat, dtype=float)


def _densify_trajectory_for_physics(traj: Trajectory, model) -> Trajectory:
    if len(traj) < 2:
        return traj
    dt = float(model.opt.timestep)
    start = float(traj.time_s[0])
    end = float(traj.time_s[-1])
    n = int(round((end - start) / dt)) + 1
    time_s = start + np.arange(n, dtype=float) * dt
    time_s[-1] = end

    def interp_array(values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 1:
            return np.interp(time_s, traj.time_s, arr)
        cols = [np.interp(time_s, traj.time_s, arr[:, col]) for col in range(arr.shape[1])]
        return np.stack(cols, axis=1)

    def interp_quat(values: np.ndarray) -> np.ndarray:
        src = np.asarray(values, dtype=float)
        indices = np.searchsorted(traj.time_s, time_s, side="right") - 1
        indices = np.clip(indices, 0, len(traj.time_s) - 2)
        t0 = traj.time_s[indices]
        t1 = traj.time_s[indices + 1]
        alpha = ((time_s - t0) / np.maximum(t1 - t0, 1e-12))[:, None]
        q0 = src[indices]
        q1 = src[indices + 1].copy()
        flip = np.sum(q0 * q1, axis=1) < 0.0
        q1[flip] *= -1.0
        out = q0 * (1.0 - alpha) + q1 * alpha
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        norm = np.where(norm < 1e-12, 1.0, norm)
        return out / norm

    return Trajectory(
        time_s=time_s,
        left_pos_m=interp_array(traj.left_pos_m),
        left_quat_wxyz=interp_quat(traj.left_quat_wxyz),
        left_gripper=interp_array(traj.left_gripper),
        right_pos_m=interp_array(traj.right_pos_m),
        right_quat_wxyz=interp_quat(traj.right_quat_wxyz),
        right_gripper=interp_array(traj.right_gripper),
        left_arm_qpos=interp_array(traj.left_arm_qpos),
        right_arm_qpos=interp_array(traj.right_arm_qpos),
    )


def _video_sample_stride(traj: Trajectory, model, render_stride: int, physical_grasp: bool) -> int:
    if not physical_grasp or len(traj) < 2:
        return render_stride
    source_dt = float(np.median(np.diff(traj.time_s)))
    physics_per_source_sample = max(1, int(round(source_dt / float(model.opt.timestep))))
    return max(1, physics_per_source_sample * render_stride)


def _physics_steps_for_sample(model, traj: Trajectory, index: int) -> int:
    if index >= len(traj) - 1:
        return 1
    dt = max(float(traj.time_s[index + 1] - traj.time_s[index]), float(model.opt.timestep))
    return max(1, int(round(dt / float(model.opt.timestep))))


def _grasp_proxy_joint_addrs(mujoco, model) -> dict[str, list[dict[str, int | None]]]:
    out = {}
    for side in ("left", "right"):
        joints = []
        for pad in ("left", "right"):
            jid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                f"{side}_proxy_{pad}_pad_slide",
            )
            if jid >= 0:
                aid = mujoco.mj_name2id(
                    model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    f"{side}_proxy_{pad}_pad_ctrl",
                )
                joints.append(
                    {
                        "qpos_adr": int(model.jnt_qposadr[jid]),
                        "dof_adr": int(model.jnt_dofadr[jid]),
                        "actuator_id": int(aid) if aid >= 0 else None,
                    }
                )
        if joints:
            out[side] = joints
    return out


def _set_grasp_proxies(
    data,
    grasp_proxies: dict[str, list[dict[str, int | None]]],
    traj: Trajectory,
    index: int,
    write_state: bool = True,
) -> None:
    open_extra_m = 0.05
    for side, grip in (("left", traj.left_gripper[index]), ("right", traj.right_gripper[index])):
        qvel = 0.0
        if index > 0:
            dt = max(float(traj.time_s[index] - traj.time_s[index - 1]), 1e-9)
            prev = traj.left_gripper[index - 1] if side == "left" else traj.right_gripper[index - 1]
            qvel = open_extra_m * (float(grip) - float(prev)) / dt
        target = open_extra_m * float(grip)
        for info in grasp_proxies.get(side, []):
            if write_state:
                data.qpos[int(info["qpos_adr"])] = target
                data.qvel[int(info["dof_adr"])] = qvel
            aid = info["actuator_id"]
            if aid is not None:
                data.ctrl[int(aid)] = target


def _virtual_gripper_joint_addrs(mujoco, model) -> dict[str, dict[str, object]]:
    out = {}
    for side in ("left", "right"):
        free_jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            f"{side}_virtual_gripper_free",
        )
        if free_jid >= 0:
            out[side] = {
                "mode": "free",
                "qpos_adr": int(model.jnt_qposadr[free_jid]),
                "dof_adr": int(model.jnt_dofadr[free_jid]),
            }
            continue

        slide_joints = []
        slide_dofs = []
        missing = False
        for axis in ("x", "y", "z"):
            jid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                f"{side}_virtual_gripper_slide_{axis}",
            )
            if jid < 0:
                missing = True
                break
            slide_joints.append(int(model.jnt_qposadr[jid]))
            slide_dofs.append(int(model.jnt_dofadr[jid]))
        ball_jid = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            f"{side}_virtual_gripper_ball",
        )
        control_body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"{side}_virtual_gripper_control",
        )
        gripper_body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"{side}_virtual_gripper",
        )
        if missing or ball_jid < 0 or control_body_id < 0 or gripper_body_id < 0:
            continue
        slide_actuators = []
        for axis in ("x", "y", "z"):
            aid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                f"{side}_virtual_gripper_ctrl_{axis}",
            )
            slide_actuators.append(int(aid) if aid >= 0 else None)
        ball_actuators = []
        for axis in ("rx", "ry", "rz"):
            aid = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                f"{side}_virtual_gripper_ctrl_{axis}",
            )
            ball_actuators.append(int(aid) if aid >= 0 else None)
        out[side] = {
            "mode": "slide_ball",
            "slide_qpos_addrs": slide_joints,
            "slide_dof_addrs": slide_dofs,
            "slide_actuator_ids": slide_actuators,
            "ball_actuator_ids": ball_actuators,
            "ball_qpos_adr": int(model.jnt_qposadr[ball_jid]),
            "ball_dof_adr": int(model.jnt_dofadr[ball_jid]),
            "control_initial_pos": np.asarray(model.body_pos[control_body_id], dtype=float).copy(),
            "gripper_initial_quat": _unit_quat(model.body_quat[gripper_body_id]),
        }
    return out


def _unit_quat(quat: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
    out = np.asarray(quat, dtype=float).copy()
    norm = float(np.linalg.norm(out))
    if norm < 1e-12:
        out[:] = (1.0, 0.0, 0.0, 0.0)
        return out
    return out / norm


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.asarray((q[0], -q[1], -q[2], -q[3]), dtype=float)


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.asarray(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dtype=float,
    )


def _quat_rotate(q: np.ndarray, vec: np.ndarray) -> np.ndarray:
    qvec = np.asarray((0.0, vec[0], vec[1], vec[2]), dtype=float)
    out = _quat_multiply(_quat_multiply(q, qvec), _quat_conjugate(q))
    return out[1:4]


def _quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    quat = _unit_quat(q)
    if quat[0] < 0.0:
        quat = -quat
    xyz = quat[1:4]
    sin_half = float(np.linalg.norm(xyz))
    if sin_half < 1e-9:
        return np.zeros(3, dtype=float)
    angle = 2.0 * np.arctan2(sin_half, float(quat[0]))
    return xyz / sin_half * angle


def _set_virtual_grippers(
    data,
    virtual_grippers: dict[str, dict[str, object]],
    traj: Trajectory,
    config,
    index: int,
    write_state: bool = True,
) -> None:
    if not virtual_grippers:
        return
    mount_quat = _unit_quat(config.virtual_gripper_mount_quat_wxyz)
    grasp_center = np.asarray(config.virtual_gripper_grasp_center_m, dtype=float)
    for side in ("left", "right"):
        if side not in virtual_grippers:
            continue
        if side == "left":
            pos = traj.left_pos_m[index]
            quat = traj.left_quat_wxyz[index]
        else:
            pos = traj.right_pos_m[index]
            quat = traj.right_quat_wxyz[index]
        world_quat = _unit_quat(_quat_multiply(_unit_quat(quat), mount_quat))
        base_pos = np.asarray(pos, dtype=float) - _quat_rotate(world_quat, grasp_center)
        base_vel = np.zeros(3, dtype=float)
        if index > 0:
            if side == "left":
                prev_pos = traj.left_pos_m[index - 1]
                prev_quat = traj.left_quat_wxyz[index - 1]
            else:
                prev_pos = traj.right_pos_m[index - 1]
                prev_quat = traj.right_quat_wxyz[index - 1]
            prev_world_quat = _unit_quat(_quat_multiply(_unit_quat(prev_quat), mount_quat))
            prev_base_pos = np.asarray(prev_pos, dtype=float) - _quat_rotate(prev_world_quat, grasp_center)
            dt = max(float(traj.time_s[index] - traj.time_s[index - 1]), 1e-9)
            base_vel = (base_pos - prev_base_pos) / dt
        info = virtual_grippers[side]
        if info["mode"] == "free":
            qpos_adr = int(info["qpos_adr"])
            dof_adr = int(info["dof_adr"])
            if write_state:
                data.qpos[qpos_adr : qpos_adr + 3] = base_pos
                data.qpos[qpos_adr + 3 : qpos_adr + 7] = world_quat
                data.qvel[dof_adr : dof_adr + 3] = base_vel
                data.qvel[dof_adr + 3 : dof_adr + 6] = 0.0
            continue

        initial_pos = np.asarray(info["control_initial_pos"], dtype=float)
        slide_delta = base_pos - initial_pos
        for axis_index, (value, qadr, dadr, aid) in enumerate(
            zip(
                slide_delta,
                info["slide_qpos_addrs"],
                info["slide_dof_addrs"],
                info["slide_actuator_ids"],
            )
        ):
            if write_state:
                data.qpos[int(qadr)] = float(value)
                data.qvel[int(dadr)] = float(base_vel[axis_index])
            if aid is not None:
                data.ctrl[int(aid)] = float(value)
        initial_quat = np.asarray(info["gripper_initial_quat"], dtype=float)
        rel_quat = _unit_quat(_quat_multiply(_quat_conjugate(initial_quat), world_quat))
        rotvec = _quat_to_rotvec(rel_quat)
        for value, aid in zip(rotvec, info["ball_actuator_ids"]):
            if aid is not None:
                data.ctrl[int(aid)] = float(value)
        ball_qpos_adr = int(info["ball_qpos_adr"])
        ball_dof_adr = int(info["ball_dof_adr"])
        if write_state:
            data.qpos[ball_qpos_adr : ball_qpos_adr + 4] = rel_quat
            data.qvel[ball_dof_adr : ball_dof_adr + 3] = 0.0


def _robot_name_cache(mujoco, model) -> dict[str, dict[str, list[int] | int | None]]:
    cache = {}
    for side in ("left", "right"):
        qpos_addrs = []
        actuator_ids = []
        for i in range(1, 8):
            jname = f"{side}_joint{i}"
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                qpos_addrs.append(int(model.jnt_qposadr[jid]))
            aname = f"{side}_joint{i}"
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid >= 0:
                actuator_ids.append(int(aid))
        gripper_id = None
        for name in (
            f"{side}_eef_claw_joint",
            f"{side}_ug_claw_joint",
            f"{side}_claw_joint",
            f"{side}_gripper",
        ):
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid >= 0:
                gripper_id = int(aid)
                break
        cache[side] = {
            "qpos_addrs": qpos_addrs,
            "actuator_ids": actuator_ids,
            "gripper_id": gripper_id,
            "gripper_ctrlrange": _actuator_ctrlrange(model, gripper_id),
        }
    return cache


def _actuator_ctrlrange(model, actuator_id: int | None) -> tuple[float, float] | None:
    if actuator_id is None:
        return None
    if not bool(model.actuator_ctrllimited[int(actuator_id)]):
        return None
    lo, hi = model.actuator_ctrlrange[int(actuator_id)]
    return (float(lo), float(hi))


def _normalized_gripper_ctrl(value: float, ctrlrange: tuple[float, float] | None) -> float:
    if ctrlrange is None:
        return float(value)
    lo, hi = ctrlrange
    alpha = min(max(float(value), 0.0), 1.0)
    return lo + alpha * (hi - lo)


def _apply_robot_targets(data, robot: dict[str, dict[str, list[int] | int | None]], traj: Trajectory, index: int) -> None:
    for side, qpos, gripper in (
        ("left", traj.left_arm_qpos[index], traj.left_gripper[index]),
        ("right", traj.right_arm_qpos[index], traj.right_gripper[index]),
    ):
        info = robot.get(side, {})
        qpos_addrs = info.get("qpos_addrs", [])
        actuator_ids = info.get("actuator_ids", [])
        for value, qadr in zip(qpos, qpos_addrs):
            data.qpos[int(qadr)] = float(value)
        for value, aid in zip(qpos, actuator_ids):
            data.ctrl[int(aid)] = float(value)
        gripper_id = info.get("gripper_id")
        if gripper_id is not None:
            data.ctrl[int(gripper_id)] = _normalized_gripper_ctrl(
                float(gripper),
                info.get("gripper_ctrlrange"),
            )


def _apply_attachments(
    data,
    block_joints: dict[str, tuple[int, int]],
    traj: Trajectory,
    events: list[AttachEvent],
    index: int,
) -> None:
    t = float(traj.time_s[index])
    for event in events:
        if not (event.start_s <= t <= event.end_s):
            continue
        if event.arm == "left":
            pos = traj.left_pos_m[index]
            quat = traj.left_quat_wxyz[index]
        elif event.arm == "right":
            pos = traj.right_pos_m[index]
            quat = traj.right_quat_wxyz[index]
        else:
            raise ValueError(f"Unknown arm in event: {event.arm}")
        adr, dof_adr = block_joints[event.block]
        data.qpos[adr : adr + 3] = np.asarray(pos, dtype=float) + np.asarray(event.offset_m, dtype=float)
        data.qpos[adr + 3 : adr + 7] = np.asarray(quat, dtype=float)
        data.qvel[dof_adr : dof_adr + 6] = 0.0


def _read_block_poses(data, block_joints: dict[str, tuple[int, int]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for name, (adr, _) in block_joints.items():
        out[name] = (
            np.asarray(data.qpos[adr : adr + 3], dtype=float).copy(),
            np.asarray(data.qpos[adr + 3 : adr + 7], dtype=float).copy(),
        )
    return out


if __name__ == "__main__":
    main()
