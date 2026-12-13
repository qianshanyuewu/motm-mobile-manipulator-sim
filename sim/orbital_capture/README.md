# 固定基座机械臂捕获运动卫星 · V1

UR5 搭配 Robotiq 2F-85 追踪一颗漂移、自旋的卫星。夹爪夹住圆柱销后继续随动，再带着目标一起减速。开爪对照从相同初态出发，手臂也会减速，卫星则继续漂移。

[闭爪捕获 MP4](media/capture.mp4) · [开爪对照 MP4](media/open.mp4) · [仿真大纲与资料调研](RESEARCH.md) · [七个工况的结果](results/checks.json)

[![双指夹持阶段的仿真画面，右侧为夹爪特写和速度曲线](media/preview.jpg)](media/capture.mp4)

下载仓库后，用浏览器打开本目录的 [demo.html](demo.html)，保留旁边的 `media/` 文件夹。点「看终态」，再切换「闭爪捕获」与「开爪对照」，可比较同一时刻的结果。网页在本地播放两段 1080p 半速视频，GitHub 文件页仅展示 HTML 源码。每帧对应 20 ms 仿真时间，接触事件按 1 ms 的轨迹记录判定。

## 主要结果

| 测量项 | 闭爪捕获 | 开爪对照 |
|---|---:|---:|
| 初始漂移速度、绕本体 X 轴自旋速度 | 80 mm/s、1°/s | 80 mm/s、1°/s |
| 双侧指垫首次都达到 0.5 N | 2.605 s | 无接触 |
| 双侧接触到开始减速之间的随动 | 695 ms、约 55.6 mm | 无夹持 |
| 6.4 秒时的质心速率 | 0.039 mm/s | 80 mm/s |

模型使用零重力、固定基座和六自由度刚性目标。控制器读取仿真真值，闭爪和减速时间预设，接触由 MuJoCo 积分求解。末段稳定允许小幅滑动。太阳翼仅用于显示。本例未覆盖视觉闭环、自由基座反作用、多轴翻滚和真机验证。

## 复现数值试验

从**仓库根目录**执行以下命令。测试环境为 Python 3.13.3、MuJoCo 4.0.1、NumPy 2.5.5。使用独立虚拟环境即可，不依赖移动操作沙盒的运行环境。

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r sim/orbital_capture/requirements.txt
.venv/bin/python -m unittest discover -s sim/orbital_capture -v
.venv/bin/python sim/orbital_capture/capture_run.py
```

[控制器](pursuit.py) 在原始关键帧基础上求取新的初始构型。只加载 XML 不会执行控制。模型复用仓库中的 [机械臂与夹爪网格](../assets/meshes/)，请保留目录结构。默认复算结果写入 `sim/orbital_capture/generated/`，与已归档的 [results/](results/) 分开。

[六项测试](test_pursuit.py) 检查确定性、轨迹连续性、初态扰动、非预期接触及异常输入。运行 [判分脚本](capture_run.py) 后，预期得到以下七个确定性结果。工况包含开发和对照用例，不能合并估计抓取成功率。

| 工况 | 预期判定 | 记录 |
|---|---|---|
| +1°/s，手腕随转，闭爪、开爪 | held、no_pad_force | [capture](results/capture.csv)、[open](results/open.csv) |
| +1°/s，固定手腕朝向 | other_contact，5.118 s 触碰右弹簧连杆 | [fixed_wrist](results/fixed_wrist.csv) |
| 纯平移，闭爪、开爪 | held、no_pad_force | [linear_capture](results/linear_capture.csv)、[linear_open](results/linear_open.csv) |
| 纯平移时指垫摩擦系数降至 0.9、随转时初速改为 +1.5°/s | 两例均为 held | [friction 与 spin_check 摘要](results/checks.json) |

每份 CSV 从 0 到 6400 ms，共 6401 行样本。卫星位姿用米和 wxyz 四元数表示，线速度以世界系表示，角速度以本体系表示。pin 和 tcp 分别表示指定夹持截面和工具中心。left_N、right_N 是各侧法向合力。完整阈值、量纲和对照解释见 [实验方法](RESEARCH.md)。

## 可选导出

生成单文件回放只需 Markdown 和仓库内的两段影片。输出为 `sim/orbital_capture/generated/demo.html`。

```sh
.venv/bin/python -m pip install Markdown==3.11.4
.venv/bin/python sim/orbital_capture/capture_page.py --standalone
```

若需重新渲染视频，先完成数值试验。以下步骤使用 macOS 系统字体、OpenGL 与支持 H.264 编码的 OpenCV。脚本重新仿真并逐列核对轨迹，导出后逐帧检查。仓库内的影片另用 H.264 压缩，保留了帧数与播放速度。

```sh
.venv/bin/python -m pip install opencv-python==5.1.0.95 Pillow==13.0.0 Markdown==3.11.4
.venv/bin/python sim/orbital_capture/capture_movie.py
.venv/bin/python sim/orbital_capture/capture_page.py --source sim/orbital_capture/generated
```

## 数据与素材

- [SPADES RT000 节选](data/SPADES-RT000-excerpt.csv) 与 [数据署名、许可、原始时间戳及核验结果](data/SPADES-RT000.json) 一起保存。Arunkumar Rathinam、Haytam Qadadri、Djamila Aouada，卢森堡大学，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 将原始 HDF5 的前 65 帧标签转为 CSV。数据卡的时钟单位和样本间隔存在冲突，速度仅作条件性估算。复核见 [audit_spades.py](audit_spades.py)。
- 仿真轨迹由本地初始状态生成。SHIRT、SPE3R、NASA CubeSat、mjorbit 等资料的适用范围及原始来源收录在 [调研第 5 节](RESEARCH.md)。
- 地球背景选用 [NASA ISS036-E-036601](https://www.nasa.gov/image-article/earths-horizon-clouds-over-south-pacific-ocean/)，经过调色、方向重映射及镜像延展。其他表面材质由模型工程生成。
