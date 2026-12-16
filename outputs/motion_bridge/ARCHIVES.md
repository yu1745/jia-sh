# 语义舞蹈模型 · 本地归档索引

**只想试用新视频**　取 semantic-v2-inference.zip，解压后看包内 README.md。约 513 MB，含冻结版推理所需权重和可选的实验手臂输出。另需 Python 环境、FFmpeg 和 NVIDIA 显卡。

**恢复首个实用候选**　取 semantic-v2-full.zip，约 24.26 GB。包括代码、权重、评分规则、训练缓存、原视频、参考结果和复现步骤。Git 标签为 semantic-v2，提交 a3c4ee0。已展开的同名目录另含原机重跑结果。

**复核后续研究**　同时取 semantic-v2-full.zip、motion-bridge-data.zip、motion-bridge-source.zip。按此顺序解到一个新目录。研究报告在 outputs/motion_bridge/README.md，复核页在 outputs/motion_bridge/review.html，复现流程在 outputs/motion_bridge/REPRODUCE.md。

推荐把 restore.py、SHA256SUMS.txt 和所需文件放在一起，通过 Python 3.11 或以上校验并解包。以下命令任选其一，目标目录必须尚不存在。

```powershell
$python = 'C:/Users/wangyu/miniforge3/envs/torch_cuda/python.exe'
& $python -B restore.py inference ..\inference-copy
& $python -B restore.py frozen ..\frozen-copy
& $python -B restore.py research ..\research-copy
```

semantic-v2-source.zip 和 motion-bridge-source.zip 是源代码快照。semantic-v2.bundle 与 motion-bridge.bundle 是相应的 Git 历史备份。仅有 Git 历史或源码不足以恢复训练。训练材料、真人视频与模型均仅作私有本地研究，请勿公开分发。所有副本当前位于同一台电脑，无法防范整盘损坏。
