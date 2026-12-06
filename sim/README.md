# SEER AMB-150 + UR5 + Robotiq 2F-85 + 双相机 MotM 仿真工程

本目录（`sim/`）包含 **纯机器人资产 + 实测参数配置表 + `MjSpec` 多场景动态装配 + 零真值双相机 MotM 全身 QP 闭环 + 网页可控交互沙盒**。

## 目录说明

```text
sim/
├── robot_params.yaml          # 唯一真机实测尺寸与相机内参配置中心（真机标定只改这里）
├── robot_model.xml            # 纯自包含机器人 MJCF
├── mobile_manipulator.xml     # 默认导出的静态整机 XML
├── scene_builder.py           # MjSpec 动态装配器
├── motm_qp.py                 # 全身松弛 QP（NEO）+ 盲区卡尔曼滤波 + 底盘延迟模型
├── dual_cam_perception.py     # 第三方 RGB-D 感知 + 腕部 D435 FK 感知 + 迟滞 S 弯避障
├── coordination_control.py    # CLI 与网页共用的底盘 A* 搜索和夹爪障碍点选择
├── dual_cam_visualizer.py     # 1600x860 中文 AR 融合与架构流视频渲染器
├── run_motm_pick_place.py     # 零真值双相机「取物 -> 避障 -> 放置」命令行批量测试/录屏
├── web_sandbox_server.py      # 网页可控沙盒后端（单线程 MuJoCo + 后台 HTTP/MJPEG）
├── web_sandbox_ui.html        # 网页可控沙盒前端（2D 拖放、运行中空投纸箱、调三脚架机位）
├── scenes/                    # 场景 MJCF（motm_pick_place / home_dining / lab_table / empty）
├── assets/                    # UR5 / 2F-85 网格（meshes/）与木纹/纸箱纹理（textures/）
├── demos/                     # 前期单模块验证脚本（run_motm / run_static_grasp / run_yolo_rgbd 等）
└── outputs/
    ├── dual_cam/              # 最新双相机成片、关键帧与评估 JSON
    ├── web_recordings/        # 网页沙盒录屏输出目录
    └── archive/               # 早期建模图与单相机基线归档
```

## 常用命令

macOS 可双击项目根目录的 `启动仿真.command`，自动启用下方第 1 项并打开浏览器。

```bash
cd /Users/cuipengju/Desktop/选题探讨/sim

# 1. 启动网页可控交互沙盒（浏览器访问 http://127.0.0.1:8765）
.venv/bin/python web_sandbox_server.py --port 8765

# 2. 零真值双相机 5 组随机测试（默认 100ms 底盘延迟）
.venv/bin/python run_motm_pick_place.py --trials 5 --seed 42

# 3. 关闭避障对照消融
.venv/bin/python run_motm_pick_place.py --trials 1 --seed 42 --no-avoidance

# 4. 录制 1600x860 中文双相机 AR + 架构流演示视频
.venv/bin/python run_motm_pick_place.py --trials 1 \
  --record-flow-video outputs/dual_cam/motm_dual_cam_pick_place.mp4

# 5. 运行归档的基础建模/回归自检（demos/ 均已支持直接运行）
.venv/bin/python demos/check_grasp_preview.py
```

### 夹爪抓取策略

双相机估计橙色圆柱杯的中心。夹爪从上方接近，水平和高度误差满足阈值后闭合，随后提起。仿真记录两侧指垫是否同时接触杯子，并在放置后检查杯子的位置和直立状态。

### 底盘搜索与夹爪速度约束

命令行和网页默认同时启用两项功能。提起和搬运期间，底盘每 0.2 秒根据外置相机的点云在 10 cm 栅格上重新搜索，路径代价包含行进时间、转向时间和障碍间隙。前瞻航点给全身 QP 提供底盘参考速度。搜索无路时，该参考速度归零，下一次搜索会重试。

放置区的常用入口被纸箱堵住时，第 5 步会沿同一桌边选取与底盘连通的备用入口，每次重规划都复核其可通行性。抵达后先沿桌边调整朝向，再进入放置阶段。可用 `.venv/bin/python demos/check_blocked_place_entry.py` 回归测试双纸箱场景和完全封堵的桌边。

第 5 步同时限制机械臂的水平伸出方向。以车头为 0°，从 UR5 安装中心指向夹持中心的连线为臂向。全身 QP 在 ±45° 边界限制继续向外转动的速度，并在侧向抓取后逐渐把机械臂收回前方。接近放置桌后恢复对放置目标的跟踪。网页俯视图显示车头、臂向和实测偏角。

在 50 Hz 的全身 QP 中，夹持中心（TCP）到最近通道障碍点的水平距离小于 0.60 m 时，控制器限制朝向该点的速度分量。上限在 0.25 m 处降为零，底盘和机械臂共同满足这一指令约束。它只覆盖两张工作台之间的感知点，物理执行仍受底盘延迟和关节滤波影响。

网页可在运行中独立切换两项策略。布局图用黄色虚线绘制搜索路径、蓝色实线绘制实测轨迹。「约束已加入 QP」表示控制器本周期加入了夹爪限速不等式。命令行可运行以下对照，使用 `--output 文件名.json` 可分别保存结果。

```bash
# 仅底盘搜索
.venv/bin/python run_motm_pick_place.py --no-tcp-damper
# 仅夹爪限速（底盘沿用 S 弯绕障）
.venv/bin/python run_motm_pick_place.py --no-base-search
# 原 S 弯控制器
.venv/bin/python run_motm_pick_place.py --no-base-search --no-tcp-damper
```

`--no-avoidance` 和网页的「启用点云避障」总开关控制全部基于障碍点云的避障功能。结果 JSON 中的 `base_search_updates` 和 `tcp_damper_steps` 分别记录搜索次数和加入夹爪约束的控制周期数。

### 全身协调对照实验

在 `sim/` 中运行下列命令，分别测试原控制器、仅底盘搜索、仅夹爪速度约束及两者组合。每种配置使用同一组初始位置和观测噪声种子。

```bash
.venv/bin/python coordination_experiment.py --seed 42 --trials 5 --output outputs/coordination/seed42.json
```

可用 `--modes base combined` 选择配置。实验在提起和搬运时用带转向代价的栅格 A* 给底盘提供参考速度，夹爪约束则在全身 QP 中限制夹持中心朝通道障碍点的水平速度。距离指标按 50 Hz 采样，夹爪与箱子的负水平间隙表示俯视投影重叠。两组种子的逐回合测量与汇总在 `outputs/coordination/paired_seeds.json`。

## 真机实测校准入口

真机量完尺寸后只需修改 `robot_params.yaml` 中 4 项：
1. `cabinet.top_height_world_m`：UR5 安装台面离地总高；
2. `arm_mount.offset_x_m` / `offset_y_m`：UR5 底座相对底盘驱动轴偏移；
3. `wrist_camera.*`：腕部 D435 挂接连杆、光心偏移、倾角、标定 `fovy_deg` 与 50 mm 基线；
4. `gripper.coupling_length_m`：法兰到 2F-85 的黑色转接座长度。
