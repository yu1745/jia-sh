# 冻结版 v2 · 本地视频推理

这个独立包只需要本地视频和运行环境。六轴使用原始 semantic-v2 检查点。实验手臂模型可选，仅在 CSV 末尾追加两列。包中没有训练集、真人视频或外部下载命令。仅供本地研究，模型与上游代码遵循各自许可。

## 快速使用

把压缩包解到空目录，进入解压根目录。原机使用下面的 PowerShell 命令，输入可以是任意本地视频路径，输出请指定新文件名。

```powershell
$python = 'C:/Users/wangyu/miniforge3/envs/torch_cuda/python.exe'
& $python -B outputs/motion_bridge/infer_video.py ".\dance.mp4" ".\result.csv"
& $python -B outputs/motion_bridge/infer_video.py ".\dance.mp4" ".\with-arms.csv" --arms
```

其他机器用 Miniforge 创建 Python 3.11.15 环境，在该环境执行 `python -m pip install -r checkpoint/requirements.txt`，确保 FFmpeg 在 PATH 中，并有支持 CUDA 12.8 与 BF16 的 NVIDIA 显卡。原机 Windows 11、RTX 5070、PyTorch 2.11.0+cu128、FFmpeg 7.1。软件和权重来自本地已验证环境。未验证其他平台。可按 SHA256.json 校验文件。

## 输入和输出

- 建议竖屏、固定机位、单个舞者。默认 `--framing fit` 完整保留画面并用灰色补边。宽屏且舞者一直居中时可用 `--framing center` 裁成竖幅，注意手臂可能出画。first、second、occlusion、wide 仅用于四个原始 30 fps 工作副本的回归测试。
- 普通输入按 30 fps 重采样，每次取 8 秒，步长 2.4 秒，最后一窗贴齐片尾。短片复制最后一帧补齐，输出剔除补帧。使用未来帧，适合离线运行。短片、镜头移动、多人和出画时可信度有限。
- 前两列为从零开始的帧号与时间秒数。x、y、z 为归一化的前、左、上语义幅度。roll、pitch、yaw 为度，偏航已展开，可超过一圈。后续 13 列为动作强度，定义见 outputs/semantic_proto/seeds_v2.json。heading_sin、heading_cos 为原始朝向向量，heading_norm 为其长度。长度接近零时反算角度易跳变，不能当作置信概率。
- `--arms` 加入 screen_arm_right、screen_arm_up，正值表示向画面右、向上，负值表示向画面左、向下。它们使用额外的视觉读出层，不改变原版的任何动作或六轴列。双臂反向时可能相互抵消。所有推理只读 RGB。
