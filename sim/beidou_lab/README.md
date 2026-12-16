# 北斗卫星双臂实验室

右臂安装在固定的 SEER AMB-150 车体上，托住北斗卫星模型。左臂安装在带脚轮的铝型材架上，夹爪悬停在星体上方。场景根据实验室照片搭建，保留双臂相对姿态，去掉了绿幕和幕架。

![双臂与北斗卫星，Blender Cycles 渲染](media/cycles_photo.png)

**当前版本为静态场景。** 卫星与右腕刚性连接，没有独立自旋。可用来核对双臂布局、夹爪间距和相机视角。已有的[卫星动态捕获 V1](../orbital_capture/)使用另一套模型和控制器。

## 运行

从仓库根目录执行以下命令。已在 macOS 和 Python 3.13 下验证，查看 MuJoCo 场景无需 Blender。

```sh
cd sim/beidou_lab
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python view.py
```

macOS 安装好依赖后也可以双击 `打开场景.command`。Windows 请使用 `py -3.13 -m venv .venv` 创建环境，把命令中的 `.venv/bin/python` 换成 `.venv\Scripts\python.exe`。

已有 MuJoCo 4.0.1 查看器时，可直接打开 [scene.xml](scene.xml) 或 [daylight.xml](daylight.xml)。两者引用同一份 [lab.xml](lab.xml) 和 `assets/`。请保留目录结构。

## 机位与光照

| 太空光照 · MuJoCo | 实验室日光 · MuJoCo |
| --- | --- |
| ![冷色侧光](media/photo.png) | ![实验室日光](media/day_photo.png) |

| 操作 | 功能 |
| --- | --- |
| 1 或 R | 回到参考照片机位 |
| 2 | 查看整台车、铝型材支架和两台机械臂 |
| 3 | 查看指垫、圆顶和帆板 |
| 4 | 从侧面查看卫星和两侧末端 |
| L 或空格 | 在太空光照与实验室日光之间切换，保留当前视角 |
| 左键拖动 | 绕焦点旋转 |
| 右键拖动或 Shift 加左键拖动 | 平移 |
| 滚轮或触控板双指滚动 | 缩放 |
| Esc | 关闭窗口 |

## 场景文件

- [lab.xml](lab.xml) 定义双臂、卫星、环境、碰撞体和相机。`assets/meshes/` 存放网格，`assets/textures/` 存放贴图。
- [Blender 工程](blender/Beidou_Lab.blend) 使用 MuJoCo 正向运动学得到的姿态和机位，内嵌 32 张卫星贴图。使用 Blender 5.3 制作，反射、景深和灯光独立设置。修改 XML 后需要单独同步 Blender 工程。
- [全部预览](media/) 包含 MuJoCo 截图（1920 × 1080）和 Blender Cycles 渲染图（2560 × 1440）。

| 机位 | MuJoCo | Blender Cycles |
| --- | --- | --- |
| 参考视角 | [预览](media/photo.png) | [渲染](media/cycles_photo.png) |
| 双臂全景 | [预览](media/overview.png) | [渲染](media/cycles_overview.png) |
| 夹爪特写 | [预览](media/detail.png) | [渲染](media/cycles_detail.png) |
| 侧面近景 | [预览](media/side.png) | [渲染](media/cycles_side.png) |

## 模型与尺寸

右侧复用已有的 `robot_model.xml` 中的 SEER AMB-150、白色设备柜和 UR5 CB3。右腕以卫星原模型的黑色支撑杆和底座直接连接末端法兰。左侧复用该模型中的 UR5、D435 和 Robotiq 2F-85，安装在参照照片搭建的带脚轮铝型材架上。卫星来自 `beidou_satellite_model/model.xml`，保留原始网格比例，帆板总跨度约 0.576 米。

根据单张照片的肩、肘、腕和帆板端点拟合相机和关节角。安装点尺寸和场地陈设均为视觉估计。坐标以米计，Z 轴朝上，参考相机沿世界 +Y 方向向下俯视约 15°。

| 位置 | X / m | Y / m | Z / m |
| --- | ---: | ---: | ---: |
| 左侧机械臂安装面中心 | -0.382 | 1.960 | 0.862 |
| 右侧机械臂安装面中心 | 0.662 | 1.110 | 0.740 |
| 星体参考点 sat_center | 0.191 | 1.626 | 1.369 |

## 静态仿真范围

两台机械臂各保留 6 个关节，另有 2 个帆板铰链。关节参考角与局部姿态已配对设置，加载或复位时直接呈现照片姿态。车体、车轮和左夹爪开度固定，关闭重力，没有驱动器。太空感来自灯光设计。线缆、室内陈设和支架为视觉几何，地面包含静态遮蔽贴图。未配置移动、闭爪、抓捕或卫星释放。

初始姿态下，左臂夹爪指垫与星体的最近碰撞几何间距约 11.5 毫米，左臂与帆板最近间距约 63.5 毫米。上述数字来自简化的碰撞几何，不能作为实机标定值。用 `verify.py` 可复查关节限位、间距、两套光照下的机位一致性以及 5,000 步内的姿态稳定性。

## 复核

在场景目录下运行第一条命令检查静态姿态。第二条命令需要图形环境，会依次渲染两套光照下的四个机位。

```sh
.venv/bin/python verify.py
.venv/bin/python view.py --check
```

预期两套场景各仿真 10 秒，接触数为 0，关节角的最大漂移不超过 1e-10 弧度，两套场景的刚体位姿与相机参数一致。
