[V5 多视角训练资源与缓存重建](tools/V5_TRAINING.md) · [工程目录、数据和各版分支](PROJECT.md) · [V5 四组对照结果](outputs/factorial_v5/README.md)

# 语义舞蹈六轴 · 首个实用候选 v2

2026-12-16 冻结，Git 标签 `semantic-v2`。模型和原始推理代码的首次提交为 `f4f06a6c1302b30d34eeaab6290e6c0e3a41fadb`。先读本页，原始[实验记录](outputs/semantic_proto/README.md)中保留了当时的工作区命令。**请用下面的隔离入口做复现**，直接运行原始训练程序会覆盖 best.pt。

## 为什么留这个版本

目标是让连续控制信号表达舞蹈的意图。人在脚下不动时仍可以向两边顶胸，弯腰和屈腿都能表达下沉，躯干不动时大幅挥臂也应该有响应。单目视频丢失了尺度和部分朝向信息，精确还原关节位置会把这些困难带到最终输出。我们把先验放到可以逐条检查的动作规则里，保留动作的方向和连续强弱，允许多个部位同时发生动作，不要求所有部位共用动作分割点。双向时间窗口允许模型看到动作后半段再解释前半段，有离线延迟。

这个版本在用户回看黑裙、腿部出画片段时首次表现出实用价值。这个判断来自观看体验。四段视频无逐帧真值，不能据此推断真人泛化率。保留四段全部输出，包含失败点，后续实验沿用相同裁剪、时间轴和输入，四段都不参与新训练。

## 算法边界

1. 用 [评分器](outputs/semantic_proto/teacher.py) 将 VMD 绑定到人体后，按渲染相机方向生成每帧 13 个连续动作强度、髋朝向正余弦和语义六轴。规则与映射系数一并锁定。X 向前、Y 向左、Z 向上，输出为归一化控制幅度，水平分量随朝向转到统一坐标系。Roll、Pitch、Yaw 单位为度，偏航误差按圆周距离算。
2. 视觉端只读 RGB。使用本项目微调过尾部的 V-JEPA 2.1 ViT-B/16，冻结并缓存特征。240 帧、30 fps、宽 224 高 384，每 4 帧一个时刻。12×7×768 空间网格经过融合、局部时序卷积、双向 Transformer 得到 96 维连续 Token，动作头恢复逐帧动作和朝向，固定可微映射输出六轴。训练联合使用动作、方向、六轴、帧差与掩码恢复损失。细节见[网络](outputs/semantic_proto/semantic_net.py)和[损失](outputs/semantic_proto/train.py)。这个版本尚未使用后续的动捕教师、真人伪标签或独立盲标。
3. 真人推理每 72 帧滑窗，末窗贴齐片尾。在原始预测空间用正弦平方权重叠加，沿时间做 σ=1.3 帧的高斯滤波，然后解码。无需 RTMPose 或 DINO。横屏和出画片段沿用固定裁剪，详见 [inference.py](outputs/semantic_proto/inference.py)。替换裁剪、改解码器、改帧率均会改变结果。

## 复现步骤

推荐直接解压完整本地归档到空目录，或者进入已展开的 `archives/semantic-v2`。本页对应的根目录下应有 checkpoint、outputs 和 work。只克隆 Git 缺少媒体、视觉权重与缓存。归档是本地研究材料，含第三方视频、模型、动作和素材，不要公开推送或再分发。备份时把完整包和校验文件复制到另一块盘。

原机在 PowerShell 进入归档根目录执行以下命令。已验证运行环境见 [environment.txt](checkpoint/environment.txt)，迁移机器时可用 Miniforge 创建 Python 3.11.15 环境并在该环境执行 `python -m pip install -r checkpoint/requirements.txt`。需 NVIDIA CUDA、BF16 和足够内存加载约 14 GB 训练特征，推荐 32 GB 以上系统内存。另需 PATH 中的 Node.js 和 FFmpeg，重画视频使用 h264_nvenc 和 Windows 中文字体。原机 RTX 5070、驱动 616.92、PyTorch 2.11.0+cu128、FFmpeg 7.1、Node 24.18.0。未在其他机器验证。

```powershell
$python = 'C:/Users/wangyu/miniforge3/envs/torch_cuda/python.exe'
$env:PYTHONUTF8 = '1'
& $python -B checkpoint/assets.py --check
& $python -B checkpoint/reproduce.py smoke
& $python -B checkpoint/reproduce.py labels
& $python -B checkpoint/reproduce.py eval
& $python -B checkpoint/reproduce.py real
& $python -B checkpoint/reproduce.py render
& $python -B checkpoint/reproduce.py train
```

所有新结果写入 `replay/semantic_proto`，重训权重写入其 retrain 子目录。快速验证可只跑 smoke 和 `real --clips occlusion`。render 使用随包的合成预测和已重跑的真人 NPZ。视频编码字节可能变化，数值比较以 NPZ 为准。复现入口直接装载基础模型和微调尾层，绕开了历史实验的无关依赖。

- [外部文件清单](checkpoint/assets.json) 记录 4,937 个文件的相对路径、大小和 SHA-256。Git 管理源码、小权重与记录，bundle 可用 `git clone semantic-v2.bundle restored` 恢复历史，接着从完整包补齐数据。可在克隆中执行 `git switch --detach semantic-v2`。仅有源码压缩包也无法代替数据。
- `outputs/semantic_proto/best.pt` 的 SHA-256 为 `3a43bcf3f9faaffa99c6d3eef400d98ce715446346bcda35bab106b5fc9bfe66`。恢复时优先使用冻结权重。标签由缓存骨架逐窗口重算，另抽一份源 VMD 验证绑定。重训从冻结的特征与标签开始，含 1,764 个训练窗口、42 个验证窗口、65 支留出动作各三套外观。这里不重训历史视觉骨干，也未打包重建全部上游渲染环境所需的素材。
- 训练种子 1303，批量 16，AdamW、EMA、混合精度、CUDA Graph，2,500 步，每 125 步评估，原版选第 1,875 步。原机在独立目录重训后，同样选中第 1,875 步，全部权重张量逐元素相同。重训受浮点和 GPU 算法影响，检查验证曲线和独立评估，不要求重新序列化的权重文件哈希相同。见[本机复核数据](checkpoint/verification.json)和[原始指标](outputs/semantic_proto/metrics.json)。

## 观察与限制

留出集共 46,800 帧，三种外观的平均绝对误差约为 X 0.090、Y 0.109、Z 0.106、Roll 3.37°、Pitch 3.14°、Yaw 8.22°。X 比恒为零的基线差，02 外观的 Z 误差偏大，横向摆臂漏报多。横屏 51 秒及黑裙片段 262.43 秒附近朝向向量接近零，偏航会跳变。后续先独立评估方向、事件覆盖和误报，再决定是否替换这个检查点。

[第一段](outputs/semantic_proto/real/first.mp4) · [第二段](outputs/semantic_proto/real/second.mp4) · [黑裙出画](outputs/semantic_proto/real/occlusion.mp4) · [横屏](outputs/semantic_proto/real/wide.mp4) · [合成对照](outputs/semantic_proto/heldout.mp4)。对应的 CSV、NPZ 与视频同目录。
