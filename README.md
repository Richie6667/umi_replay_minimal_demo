# UMI MuJoCo Replay Minimal Demo

这是一个可独立展示的最小实现包，用于演示 UMI 标定验证任务中的 MuJoCo
replay 链路。

包内只保留当前可运行闭环：

- 两个虚空 UMI 夹爪，无完整机械臂。
- 每个虚空夹爪由 3 个平移 joint 和 1 个 ball joint 控制。
- 4 个 3cm 积木和坐标纸场景。
- `+X` 前、`+Y` 左、`+Z` 上坐标系。
- 指尖小 box 作为有效夹取碰撞体。
- fake TCP 轨迹 replay。
- 输出 MuJoCo `simulate` 可打开的 MJCF、MP4 视频和最终 metrics。

## 目录

```text
.
├── README.md
├── requirements.txt
├── scripts/
│   ├── run_dry_scene.sh
│   └── run_fake_large_1.sh
└── umi/
    ├── config.py
    ├── metrics.py
    ├── replay.py
    ├── scene.py
    ├── trajectory.py
    ├── umi_gripper_v3/
    │   └── mjcf/
    │       ├── umi_gripper_v3_simp.xml
    │       └── meshes/umi_gripper_v3/hulls/*.stl
    └── out/
        └── fake_large_1/
```

## 环境

建议使用已有 Python 环境安装依赖：

```bash
pip install -r requirements.txt
```

系统里还需要能运行 MuJoCo 的 `simulate` 命令，用于直接查看导出的 MJCF。

## 快速演示

从本包根目录运行：

```bash
bash scripts/run_fake_large_1.sh
```

这会运行 `large_1` fake contact replay，并输出：

```text
umi/out/fake_large_1/large_1_replay.mp4
umi/out/fake_large_1/scene_simulate.xml
umi/out/fake_large_1/large_1_simulate.xml
umi/out/fake_large_1/large_1_metrics.json
```

其中 `large_1_metrics.json` 会记录最终积木误差，也会记录左右 UMI
起点和终点相对 home 位的偏差，方便检查 replay 输入轨迹是否真的回到了
物理起始点。

只生成场景 XML，不跑仿真：

```bash
bash scripts/run_dry_scene.sh
```

打开 MuJoCo 场景：

```bash
simulate umi/out/fake_large_1/scene_simulate.xml
```

打开带 `initial` 和 `replay_final` keyframe 的场景：

```bash
simulate umi/out/fake_large_1/large_1_simulate.xml
```

## 直接运行 Python

```bash
python3 -m umi.replay \
  --experiment large_1 \
  --physical-grasp \
  --out-dir umi/out/fake_large_1 \
  --video-width 640 \
  --video-height 480 \
  --render-stride 1
```

其它 fake 任务也可以直接换 `--experiment`：

```text
large_1
large_2
large_3
fine_a_up
fine_c_left
fine_b_down
fine_d_right
```

## Replay 输出诊断

每次运行 `python3 -m umi.replay` 后，`<out-dir>/<experiment>_metrics.json`
都会包含：

- `errors`：积木最终位置/角度相对任务目标的误差。
- `trajectory_home_diagnostics`：左右 UMI 起点和最后一帧相对 home 位的误差。

`trajectory_home_diagnostics` 固定包含 4 条记录：

```text
left_home
right_home
left_final_home
right_final_home
```

每条记录都包含：

```json
{
  "name": "left_final_home",
  "side": "left",
  "index": 761,
  "time_s": 25.3599,
  "source_m": [0.20809, 0.41218, 0.13312],
  "target_m": [0.21805, 0.41, 0.13488],
  "delta_m": [-0.00996, 0.00218, -0.00176],
  "delta_mm": [-9.956, 2.178, -1.756],
  "error_m": 0.01034,
  "error_mm": 10.34,
  "xy_error_m": 0.01019,
  "xy_error_mm": 10.19,
  "source_quat_wxyz": [1.0, 0.0, -0.00078, -0.00004],
  "target_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
  "quat_error_deg": 0.089
}
```

这里的 `source_m` 是 replay 输入轨迹在该帧的 TCP 坐标，`target_m` 是
`SceneConfig.left_home_m/right_home_m`。`left_final_home/right_final_home`
用于看实验结束时 UMI 是否回到了起始 home 位。姿态误差默认用同侧第 0 帧
姿态作为回 home 的参考姿态。

注意：`umi.replay` 默认只报告这些偏差，不会自动移动、旋转或缩放输入轨迹。
转换脚本默认也不对齐初始点坐标；如果要生成对齐版本，需要在转换阶段显式加
`--align-initial-pose-to-config --align-initial-side both`。

## 当前限制

- 这是最小演示包，只包含虚空夹爪方案，不包含完整二代臂。
- replay 入口仍然是 CSV/NPZ TCP 轨迹；ROS 2 bag 需要先用脚本转换。
- fake 轨迹用于验证接口、接触和输出链路，不代表真实采集数据。
- `large_2` 是贴面旋转任务，fake contact replay 会扰动底层积木，目前只适合展示流程。

## 真机数据接入

如果你手里是 ROS 2 bag，先转成 replay 需要的 NPZ/CSV。默认版本只解析
`/robot/vio/*_gripper/pose` TCP 轨迹，不对齐初始点坐标：

```bash
python3 scripts/convert_rosbag_to_replay_npz.py \
  map_results/32f7e54bf7990a4e09ae7d4e17edc907_images_map_db_umi \
  --out umi/out/real_large_1.npz \
  --csv-out umi/out/real_large_1.csv \
  --summary-out umi/out/real_large_1_summary.json \
  --source-frame tcp
```

如果需要另存一版“左右手分别对齐到 config home 位”的轨迹，再显式加对齐参数：

```bash
python3 scripts/convert_rosbag_to_replay_npz.py \
  map_results/32f7e54bf7990a4e09ae7d4e17edc907_images_map_db_umi \
  --out umi/out/real_large_1_init_aligned.npz \
  --csv-out umi/out/real_large_1_init_aligned.csv \
  --summary-out umi/out/real_large_1_init_aligned_summary.json \
  --source-frame tcp \
  --align-initial-pose-to-config \
  --align-initial-side both
```

然后直接 replay：

```bash
python3 -m umi.replay --experiment large_1 --trajectory umi/out/real_large_1.npz --out-dir umi/out/real_large_1
```
