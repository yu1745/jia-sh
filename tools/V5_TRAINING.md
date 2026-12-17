# V5 多视角训练交接

使用分支 `collab/v5-training`，建议在新的检出目录执行。以下流程对应
`outputs/semantic_v5/train_main.py four`，涵盖基础、扩充、背面、侧面四组。
不含 random360、C40、真人评估或 V3 重新制标流程。

```powershell
git fetch origin
git switch collab/v5-training
python tools/check_project.py --deep
python tools/v5_setup.py check
```

在项目已有的 CUDA Python 环境中执行，使用 NumPy、SciPy、PyTorch、OpenCV、
timm、safetensors、moderngl 5.12.0 和 glcontext 3.0.0。
原生渲染需要 OpenGL 4.3 和可用的 GPU，训练需要支持 BF16 的 CUDA 显卡。
检查模式恢复资源、核验 SHA-256、模型结构、动作顺序和划分。预期输出
`V5 verified: 1727 42 195`，依次为训练、验证和测试窗口数。
请勿使用 python -O，以免跳过断言。

## 视觉特征

下列两个文件沿用本地已有的 V-JEPA 权重，放在仓库相对路径下。

- `work/jepa/model.safetensors`，V-JEPA 2.1 ViT-B/16 基础权重
- `outputs/jepa/hi/best.pt`，项目微调权重，包含 tail

```powershell
python tools/v5_setup.py smoke
python tools/v5_setup.py features
python outputs/semantic_v5/train_main.py four
```

smoke 先对四组各跑一个 240 帧窗口，输出形状应为 (1, 240, 34)。
features 从 VMD、人体和配方重建特征，写到 work/jepa/probe 和 work/semantic_v5。
每个窗口为 60 × 84 × 768 个 FP16 数值。共 1985 个窗口，约 15.37 GB，
其中包含 21 个在训练时过滤的扩充窗口。还需给动作文件和临时文件留空间。
基础组按窗口续跑，其他三组按整组续跑。已有文件会复用，请勿混入其他实验的缓存。
训练入口一次把数据读入内存，拼接时存在额外副本，建议使用有充足可用内存的机器。
训练会更新 outputs/semantic_v5/four 下的模型和日志。

## 复现范围

data/v5 提供原始 V4 初始化权重、8 个 Rocketbox 人体及许可、无损压缩的最终动作标签、
清洗权重和索引。手动下载的真人视频、视觉特征、原始骨骼数组和背景缓存均未纳入。
extra.npz 仅含 labels 和 ids。旧流程中依赖 j 的重新制标脚本需要另行生成骨骼数据。
本入口使用原生 OpenGL 和按 bgseed 生成的窗帘背景，沿用 V5 的视角、数据划分和
编码器采样方式。历史浏览器渲染的材质、背景随机状态、像素和训练指标可能不同。
