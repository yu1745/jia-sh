# 研究分支的恢复与重跑

原版六轴的封存、训练和回放请先看[根目录说明](../../README.md)。这里的动作研究在独立分支进行，不能覆盖冻结权重。存档保存在项目根目录的 archives 中，文件都在同一台电脑。未配置 Git 远端，未上传任何视频、模型、标签或代码。完整包和研究包含第三方素材，仅供原机私有研究。

## 选择要恢复的内容

准备 Python 3.11 或以上，进入 archives 文件夹。需要 restore.py、SHA256SUMS.txt 及相应压缩包。恢复工具先验证压缩包 SHA-256，再写入一个**不存在的目录**。请根据需要选择一条命令。支持 ZIP64 的解压软件也可手动按顺序解压。

```powershell
$python = 'C:/Users/wangyu/miniforge3/envs/torch_cuda/python.exe'
& $python -B restore.py inference ..\inference-copy
& $python -B restore.py frozen ..\frozen-copy
& $python -B restore.py research ..\research-copy
```

| 模式 | 本地压缩包 | 包含内容 |
|---|---|---|
| inference | semantic-v2-inference.zip | 约 513 MB，原版六轴及可选画面手臂分支，使用方法见包内 README.md |
| frozen | semantic-v2-full.zip | 约 24.26 GB，原始冻结权重、基础视觉模型、外部清单、重训缓存、原视频、参考结果 |
| research | semantic-v2-full.zip、motion-bridge-data.zip、motion-bridge-source.zip | 在原始文件上叠加约 4.68 GB 数据补充及研究代码和报告，三者都需要 |

语义版 Git 历史在 semantic-v2.bundle，研究版历史在 motion-bridge.bundle。前者仅到冻结版。后者额外包含 research/motion-bridge 分支及目视表格。可用 `git bundle verify` 检查，或用 `git clone -b research/motion-bridge motion-bridge.bundle repo` 在新位置恢复 Git。Git 不收录原始视频、训练数据和研究大权重。恢复研究版 Git 工作目录时，在克隆根目录展开 semantic-v2-full.zip、motion-bridge-data.zip，最后用 motion-bridge-source.zip 覆盖同名源码，以保持研究版文件。不要在现有工作目录或冻结目录上执行覆盖。

## 环境与校验

已用 Windows 11、RTX 5070、Miniforge torch_cuda、Python 3.11.15、CUDA 12.8 运行。优先使用原有环境，其他环境按 [checkpoint/requirements.txt](../../checkpoint/requirements.txt) 配置。重新提取真人二维点需要 onnxruntime 1.28.0，重新下载数据需要 requests。数据包已含原始 ZIP 和 RTMPose ONNX，日常评估不需要网络。需 PATH 中的 FFmpeg、ffprobe，完整基线回放还需 Node.js 和 NVENC。

以下命令在刚恢复的 research-copy 目录运行。载入 Python 时使用 -B，避免写字节码。**仅在副本执行重训**，重训会更新副本的研究权重、日志和报告。冻结版的六轴模型不参与参数更新。

```powershell
$env:PYTHONUTF8='1'
& $python -B checkpoint/assets.py --check
& $python -B outputs/motion_bridge/supplement.py --check
& $python -B outputs/manual_audit/validate.py
& $python -B outputs/motion_bridge/verify.py
& $python -B outputs/motion_bridge/run.py evaluate
```

校验数据分别为冻结版 4,937 个和研究版 210 个外部文件。完整性检查应在重训前做。复核页面直接打开 outputs/motion_bridge/review.html，保持 review_data.js 和 assets/videos 在旁边。页面用本地无声 H.264 副本，按 30 fps 保留工作帧号。浏览器中导出的复核 JSON 与原表按 id 对应，任何修改都不会自动进入训练。

## 从缓存重新训练

```powershell
& $python -B outputs/motion_bridge/run.py motion
& $python -B outputs/motion_bridge/run.py rgb
& $python -B outputs/motion_bridge/run.py readout
& $python -B outputs/motion_bridge/run.py evaluate
```

若还要重新生成真人运动配对、视频缓存和 PCA，可在上述步骤之前执行 `run.py data`，或一次执行 `run.py all`。此时需要额外约 10 GB 中间空间。数据阶段仍从封存的历史渲染特征与连续 VMD 身体轨迹缓存开始，未重新渲染全部 VMD，也没有重训 V-JEPA。使用相同随机种子时仍可能有不同设备、计算库和混合精度带来的差异。历史冻结版已实测权重逐元素一致。研究包保存全部训练权重，并验证了从权重重跑评估。另从展开的独立副本重新训练了三维教师、第二折去偏差 RGB 学生（种子 515）和加权伪标签动作探针，三者共 131 个张量逐元素一致。见 [复核记录](verification.json)。未在其他机器完整重训全部研究模型。

| 阶段 | 入口、数据和结果 |
|---|---|
| 数据 | [paired.py](paired.py) 对真实 FLD 画面使用 RTMPose。[align.py](align.py) 对时，传感器关节按 COCO 肩至踝顺序取上臂起点、前臂起点、手、股骨起点、小腿起点、脚。[cache_rgb.py](cache_rgb.py) 和 [pca_rgb.py](pca_rgb.py) 分别提取两套特征。 |
| 教师 | [motion.py](motion.py)、[train_motion.py](train_motion.py)。3D 只用部位方向，2D 读归一化相对轨迹和置信度。随机视角在 2D 和 3D 之间共享。5 组各 5,000 步，种子 2412，批量 64。 |
| 视觉 | [train_rgb.py](train_rgb.py)。132 组各 2,400 步，包含固定划分、三折、种子 125、515、918、两种空间输入与不同老师。固定划分的额外真人监控指标不参与选模，三折日志中 realdev 的 0 是未测占位，不参与统计。 |
| 读出 | [probe.py](probe.py) 12 组各 2,400 步，种子 772。[arms.py](arms.py) 18 组各 2,400 步，输出画面动作，种子同视觉阶段。各控制组的监督信号在 [arm_targets.py](arm_targets.py)。 |
| 评估 | [folds.py](folds.py) 逐编舞比较，[sensitivity.py](sensitivity.py) 改动参考对时，再以共同有效帧衡量差异。[compare.py](compare.py)、[diagnose.py](diagnose.py)、[screen_events.py](screen_events.py) 只读四段评估视频的缓存。[retrieval.py](retrieval.py) 在不同来源之间比较同向与反向事件的相似度。 |

研究包包含缓存和 168 份 PT 文件，其中 167 个神经网络检查点及一份 PCA 参数。训练合计 413,800 个优化步，分散在多个对照组。相同输入复用特征。不应解释为某个单模型持续训练了这么多步。

## 录像与来源

研究包中的 EMOKINE 对应 [Zenodo 7821844](https://zenodo.org/records/7821844)，原始文件 MD5 为 58a42e6a2fc8687fc095761cc648c53b，保存为 work/motion_bridge/verified.zip。原始作者为 Julia F. Christensen、Andrés Fernández、Rebecca A. Smith、Georgios Michalareas、Sina H. N. Yazdi、Fahima Farahi、Eva-Madeleine Schmidt、Nasimeh Bahmanian、Gemma Roig。许可和处理说明见 [研究报告](README.md)。四段用户提供的 B 站工作视频仅用于评估。部分历史轨迹缓存文件名包含 dino，当前路径只读取已有 RTMPose 点及检测分数，没有将 DINO 特征输入教师或学生。
