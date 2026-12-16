# 移动操作机器人仿真与双相机 MotM 可控沙盒工程

硬件原型：**SEER AMB-150 两轮差速底盘 + UR5（6 轴）+ Robotiq 2F-85 夹爪 + 腕部 RealSense D435 + 外置第三方 RGB-D**。

## 北斗卫星双臂实验室

双 UR5 静态场景。固定车体上的右臂托举卫星，左臂夹爪靠近星体。提供四个机位、太空光照与实验室日光，可在 MuJoCo 中交互查看。

[场景与运行说明](sim/beidou_lab/) · [MuJoCo 全景](sim/beidou_lab/media/overview.png) · [Cycles 渲染](sim/beidou_lab/media/cycles_photo.png) · [Blender 工程](sim/beidou_lab/blender/Beidou_Lab.blend)

## 卫星动态捕获 V1

固定基座 UR5 追踪自旋卫星的抓取销，闭爪后继续随动并平滑减速。开爪对照使用相同初态和手臂控制律。该实验独立于移动操作沙盒。

[实验与运行说明](sim/orbital_capture/) · [闭爪视频](sim/orbital_capture/media/capture.mp4) · [开爪视频](sim/orbital_capture/media/open.mp4) · [仿真大纲与调研](sim/orbital_capture/RESEARCH.md)

## 目录结构

```text
选题探讨/
├── README.md                     # 本文件（项目总览与快速入口）
├── 启动仿真.command              # macOS 双击启动网页沙盒
├── docs/                         # 课题选题探讨、多轮评审与汇报简报归档
│   ├── README_FINAL_DECISION.md  # 选题联合裁决总纲
│   ├── topic_briefing.html       # 可视化选题简报
│   └── 00_CONTEXT.md ~ 04_*.md   # 背景约束与多轮推演记录
└── sim/                          # MuJoCo 仿真、双相机 MotM 闭环与网页可控沙盒
    ├── README.md                 # 仿真工程详细命令与标定指南
    ├── robot_params.yaml         # 唯一真机尺寸与相机标定配置中心
    ├── robot_model.xml           # 纯机器人本体 MJCF
    ├── mobile_manipulator.xml    # 导出的静态整机 XML
    ├── scene_builder.py          # MjSpec 动态装配器
    ├── motm_qp.py                # MotM 全身松弛 QP（NEO）+ KF + 延迟模型
    ├── dual_cam_perception.py    # 零真值双相机感知 + 迟滞 S 弯避障
    ├── coordination_control.py   # 底盘 A* 路径搜索与夹爪接近速度约束的感知输入
    ├── dual_cam_visualizer.py    # 离线 1600x860 中文 AR 架构流渲染器
    ├── run_motm_pick_place.py    # 命令行 5 组随机测试 & 高清录屏脚本
    ├── web_sandbox_server.py     # 网页可控沙盒后端服务（MJPEG + REST API）
    ├── web_sandbox_ui.html       # 网页可控沙盒中文交互控制台
    ├── scenes/                   # 多场景 MJCF（含 6 纸箱动态沙盒 motm_pick_place.xml）
    ├── assets/                   # 原厂 UR5/2F-85 网格与场景/纸箱纹理
    ├── demos/                    # 早期单模块/单相机验证与回归脚本归档
    └── outputs/
        ├── dual_cam/             # 最新双相机零真值演示视频、4 张关键帧与测试 JSON
        ├── web_recordings/       # 网页沙盒一键录制的 MP4 输出目录
        └── archive/              # 前期建模展示图与上一代单相机基线结果
```

## 快速启动

### 1. 启动网页可控交互沙盒

在 Finder 里双击项目根目录的 `启动仿真.command`。它使用 `sim/.venv` 启动服务，就绪后自动打开 [网页沙盒](http://127.0.0.1:8765)。页面打开后可先调整场景，再点击「开始运行」。结束时在启动服务的终端窗口按 `Ctrl+C`。

也可在项目根目录运行 `./启动仿真.command`；如果默认端口已被占用，运行 `./启动仿真.command --port 8766`。

### 2. 运行 5 组零真值随机压力测试或录制高清架构演示视频
```bash
cd /Users/cuipengju/Desktop/选题探讨/sim

# 5 组配对测试位置，默认启用底盘搜索与夹爪接近速度约束
.venv/bin/python run_motm_pick_place.py --trials 5 --seed 42

# 录制 1600x860 中文双相机 AR + 架构流视频
.venv/bin/python run_motm_pick_place.py --trials 1 \
  --record-flow-video outputs/dual_cam/motm_dual_cam_pick_place.mp4
```
