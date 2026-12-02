# Unitree G1 开放环境行走仿真

这个仓库可以在 MuJoCo 中运行宇树 G1 29 自由度人形机器人的室内外导航，比较不同步态在横坡、凸石和台阶上的表现，并复现实验使用的训练与评估流程。默认导航组合使用 Holosoma FastSAC 步态、通行感知网络和局部导航器。复杂地面候选另提供本体坡度预测和速度反馈。

## 快速开始

使用 Python 3.10 或更新版本，在仓库根目录建立独立环境。交互窗口需要可用显示器，输出视频时使用 FFmpeg 或带 MP4 编码支持的 OpenCV。

```bash
python -m venv .venv
# Linux 或 macOS
source .venv/bin/activate
# Windows PowerShell 则运行 .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python evaluate.py --cases curb --seeds 843019 --workers 1 --out outputs/curb.json
python replay.py --case curb --seed 843019
```

无窗口的数值评估使用 CPU。使用 `--video outputs/curb.mp4` 可将实际仿真轨迹录制成视频；无显示器的 Linux 录制环境还需要可用的 EGL 图形驱动。评估输出中的 `passed`、`fallen` 和 `checks` 分别记录任务是否通过、是否跌倒和各项判据。

## 行走与地形

| 用途 | 权重或控制器 | 复现入口 |
| --- | --- | --- |
| 八类室内外导航 | Holosoma FastSAC，配合通行感知 ONNX | [行走权重](holosoma_baseline/fastsac_g1_29dof.onnx) · [感知权重](runs/vision01/perception.onnx) · [导航评估](evaluate.py) |
| 本体坡度估计与闭环速度控制 | 原生 100 维输入、29 维动作 ONNX，另含步态反馈和制动参数 | [第二轮组合](runs/round2/gated/gait.json) · [物理参数扰动评估](transfer_eval.py) |
| 双深度行走对照 | Amazon RPL 前后双深度蒸馏学生 | [来源和输入格式](public_round2/README.md) · [开发对照](public_round2/development_comparison.json) |
| 固定参考动作跟踪 | SuperMimic 第三方复现的 v1.1 权重和配套目标表 | [模型获取与运行](motion_imitation/README.md) |

地形评估要求机器人接触实际场景几何，并在直行、转向和停车阶段满足跟踪判据。导航还考察家具绕行、门槛、路缘、临边停车、行人让行以及失深停车恢复。默认步态每 20 ms 输出关节目标，物理引擎每 2 ms 更新一次。环境观测来自模拟测距与定位；使用闭环速度反馈的控制器还依赖模拟里程计。仓库中的结果均为仿真验证。

```bash
python rough_eval.py --gait runs/round2/gated/gait.json --cases stairs --seeds 9721003 --workers 1 --out outputs/stairs.json
python round2_eval.py --split confirmation --gait runs/round2/gated/gait.json --out outputs/confirmation
python compare_rough.py --candidate runs/round2/gated/gait.json --seed 9721003 --out outputs/rough.mp4
```

## 实验记录

- 首轮默认导航通过 32/32 个留出回合，同一步态的独立盲行地形测试通过 5/12。[首轮训练与验收](首轮训练与验收.md) · [导航明细](runs/holdout/navigation.json) · [盲行地形明细](runs/holdout/rough.json)
- 第二轮最终地形面板中，本体反馈候选通过 32/36，上一轮默认策略通过 16/36，RPL 通过 24/36。本体反馈候选在同批新导航布局中通过 64/64，在先前 48 个导航布局的回归中通过 46/48。[第二轮协议](runs/round2/验证协议.md) · [完整对照与局限](runs/round2/训练与结果.md) · [横坡及台阶回放](runs/round2/横坡与台阶对照.mp4)
- 第三轮沿用物理地形判据，分别设置闭环选模、独立评估和既有布局回归。[第三轮协议](runs/round3/验证协议.md)

## 训练

如需重新训练，先安装与计算平台匹配的 PyTorch，再安装训练依赖。监督学习脚本支持 CUDA，步态搜索及闭环选模通过并行 CPU MuJoCo 回合计算回报。输出请使用新目录。

```bash
python -m pip install -r requirements-training.txt
python train_perception.py --device cuda:0 --out outputs/vision
python train_proprio_slope.py --protocol legacy --device cuda:0 --out outputs/proprio
```

监督训练的布局、物理选模和留出地形分别记录；历史模型与逐回合 JSON 保存在 `runs/`。各阶段的种子、网络参数与选模明细见对应实验记录。[开源选型与评估设计](开源选型与验收.md)

## 上游来源与许可

| 来源 | 仓库内使用内容 | 许可与声明 |
| --- | --- | --- |
| [Unitree MuJoCo](https://github.com/unitreerobotics/unitree_mujoco)、[Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) | G1 模型、网格和速度策略；部分派生实验保留原始 actor | [模型 BSD-3-Clause](unitree_baseline/assets/LICENSE-model) · [策略 Apache-2.0](unitree_baseline/assets/LICENSE-policy) |
| [Amazon FAR Holosoma](https://github.com/amazon-far/holosoma) | 速度策略 ONNX 和部署配置；闭环控制及本体训练以其为基线 | [Apache-2.0](holosoma_baseline/LICENSE) · [NOTICE](holosoma_baseline/NOTICE) |
| [Amazon FAR RPL](https://github.com/amazon-far/RPL) | 双深度学生模型及推理接口 | [Apache-2.0](public_round2/LICENSE) · [NOTICE](public_round2/NOTICE) |
| [SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real) | 原生 G2 仿真源码。可选脚本按固定 Release 下载校验配套模型和动作 | [代码 MIT](motion_imitation/upstream/LICENSE) · [第三方与数据条款](motion_imitation/upstream/LICENSES/THIRD_PARTY_NOTICES.md) |
