# G1 参考动作跟踪

先查看[上游 v1.1 Release](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.1)与[第三方数据声明](upstream/LICENSES/THIRD_PARTY_NOTICES.md)。如适用条款允许你的用途，在本目录运行 `python fetch_release.py`。该脚本读取上游约 276 MB 的压缩包，校验整包 SHA256，只安装运行所需的 ONNX、部署配置和参考动作表，并逐文件校验。已安装且校验匹配时会直接返回。

从本目录执行 `python run_tracking.py`，可用 CPU MuJoCo 和 ONNX Runtime 运行 21.92 秒的固定舞蹈参考跟踪。需要 Python 3.10 及以上、NumPy、MuJoCo、ONNX Runtime，以及相邻的 `../unitree_baseline/assets`。完整输出写入 `tracking_result.json`。可用 `--out PATH` 指定另一位置。

此处复用南京大学团队开源复现的原始 `sim2sim.g2_run`、`DeployCore`、IMU 和腰部模型，源码固定到提交 `f8f60d7bbdba68468c050ef100af02d752ca238e`。`e24_0355000` 专门针对同一发布包里的 `shanshen_duosuomao_lean35kfs_pad2` 优化。运行入口先按上游 SHA256 校验相配的 ONNX、部署配置与动作表。[源码](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/tree/f8f60d7bbdba68468c050ef100af02d752ca238e) · [v1.1 权重和动作](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/releases/tag/v1.1)

本例采用上游 G2 地面配置，控制频率 50 Hz，物理频率 1 kHz，名义增益，延时 0 ms，无额外负重，摩擦系数 1.0。腰部耦合、腰部滚转范围与阻尼，以及陀螺仪饱和模型，取自作者的 e24 检验脚本。原厂场景、机器人 XML 和网格固定到 `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`。[上游检验配置](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real/blob/f8f60d7bbdba68468c050ef100af02d752ca238e/scripts/train/gate_lean35kfs.sh) · [宇树场景](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1)

上游代码的 MIT 许可证与第三方声明见 `upstream/LICENSE`、`upstream/LICENSES/THIRD_PARTY_NOTICES.md`。作者注明发布权重训练用到了 BONES-SEED，使用权重时也需核对其数据条款。
