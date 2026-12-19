# V3 批量舞蹈样本

本批包含 4,608 个 8 秒窗口。每个窗口有 240 帧运动标签和 60 帧输入画面，覆盖三个轨道的 8,211 种组合。每段画面使用固定相机、女性人体和室内背景。每个样本保留动作计划和人体参数，视频画面可按需重建。生成器和动作定义见项目中的 `scripts/action_query/DANCE.md`。

| 划分 | 窗口 | 时长 | 脚步与躯干组合 | 加上手势后的组合 | 人体编号 |
|---|---:|---:|---:|---:|---|
| train | 4,096 | 9 小时 6 分 8 秒 | 419 | 7,123 | 01、03、05、07、08、09 |
| dev | 256 | 34 分 8 秒 | 32 | 544 | 02 |
| test | 256 | 34 分 8 秒 | 32 | 544 | 04 |

各划分的基础动作可以相同，脚步和躯干的配对不会跨集合。更换手势不会让一套脚步和躯干进入另一个集合。人体编号也互斥。时间为独立窗口累加，轨道和编舞规则在窗口间复用。每个窗口截自连续八拍，组合覆盖按在窗口内出现至少 45 帧计，部分组合只出现其中一段。训练集另有 205 个带跳跃或跪起的窗口。dev 和 test 不检验这类过渡。

## 文件

- `artifacts/action_query/dance_v3_4608/` 下的 `train_index.json`、`dev_index.json`、`test_index.json` 包含每个样本的项目相对路径、实际 BPM、人体、裁切和组合编号。
- `score/划分/编号.json` 记录每个八拍的轨道、时间、相机、房间、生成结果与重采样原因。以其中的 plan.bpm 为准。部分过渡在原定速度下放不下完整跪起，实际速度已调低。
- `motion_audit.json` 记录运动质量。特征全部生成并校验后产生 `complete.json`。进度可看 `progress.json`，其中 counts 为特征文件的已完成数。
- `cache/action_query/dance_v3_4608/motion/` 保存运动和求解后标签。每个 NPZ 包含 motion、shadows、support、air、signed_view、roll、shoulder_roll、knee、pitch、twist、pelvis、hands、feet、knees、head 和 beat。角度以度计，三维关节位置以米计。motion 为项目的骨骼控制格式。
- 对应的 `features/` 为原版冻结 V-JEPA ViT-B/16 的特征。每四帧取一帧，224 × 384 竖幅。x 是 30 × 84 × 768 的 FP16 数组，y 为 240 帧侧倾角除以 25，yaw 为相机相对偏航角的绝对值。另有身体、裁切、拍位、支撑、腾空、膝和骨盆标签。原图不写入训练缓存。

## 缓存位置

`scripts/action_query/action_cache_paths.py` 统一选择这一系列实验的缓存位置。默认使用项目的 `cache/action_query/<名称>`。如需将新缓存放在另一块盘上，在不进 Git 的 `work/local-cache.json` 中填写 `root` 和 `pinned_local`。前者是已经存在的绝对目录，支持 UNC 路径，后者列出继续从本地读取的库名。

```json
{
  "root": "//server/share/jia-sh-cache",
  "pinned_local": ["dance_v3_4608", "roll_scale", "roll8", "primitives"]
}
```

使用共享盘前先创建其下的 `action_query` 子目录。环境变量 `JIA_SH_CACHE_ROOT` 可临时覆盖根目录。指定为本地的库始终保留原路径。旧版 Action Query 库在本地仍有 NPY 或 NPZ 时也继续从本地读取，清空后再启动程序会选用新位置。共享盘不可用时，依赖共享盘的任务会报错。已有文件不会自动搬迁。舞谱、索引、报告、训练检查点仍在本地 `artifacts/`。对共享盘的缓存，索引记录 UNC 绝对路径，读取器按当前配置直接定位。

新批次先在启动各条命令的同一 PowerShell 会话中设置 `$env:JIA_DANCE_RUN = 'dance_v3_next'`，然后执行生成计划及后续步骤。名称只控制保存位置，不改变随机种子或动作划分。默认名称为 `dance_v3_4608`。做独立扩量实验时需要另外设计新的采样计划，避免把同一批动作重复计数。

在项目根目录运行 `powershell.exe -NoProfile -File .\tools\Clear-DanceCache.ps1 -Detail` 可预览旧实验和用户级缓存。可选 `-Scope Project` 或 `-Scope External`。加 `-Apply` 后查看本次统计，输入 `CLEAR` 才会永久删除所列缓存。清理前请停止相关训练和构建。脚本不会删除共享盘内容。

## 从本地文件使用

在项目根目录执行，使用 torch_cuda Python 环境。数据集按原生窗口单独读取。不能把相邻两条样本当作正反方向配对。

```python
import sys
sys.path.insert(0, "scripts/action_query")
from dance_batch_dataset import DanceDataset
from torch.utils.data import DataLoader

# 默认严格要求该划分完整。生成过程中可显式设置 available_only=True
train = DanceDataset("train")
batch = next(iter(DataLoader(train, batch_size=10, shuffle=True, num_workers=0)))
print(batch["x"].shape, batch["y"].shape)
```

生成单个完整人体预览可使用下列命令。预览保留 30 FPS 的完整画幅，训练中的裁切另由 job.bottom 决定。

```powershell
python scripts/action_query/primitive_bank.py --replay artifacts/action_query/dance_v3_4608/score/train/00000.json --out artifacts/action_query/dance_v3_4608/example --video
```

## 使用舞谱归档重建

`dance_v3_scores.zip` 只打包计划、舞谱、索引、校验信息和本说明。解压到项目的 `artifacts/action_query/dance_v3_4608/`。需要同一版项目代码、依赖、Rocketbox 骨骼和 GLB 人体。渲染与提取需要 OpenGL、CUDA 和 `work/jepa/model.safetensors`。归档未包含这些资源、模型、视频或特征缓存。

```powershell
python scripts/action_query/dance_batch_motion.py --workers 2
python scripts/action_query/dance_batch_dataset.py
python scripts/action_query/dance_batch_features.py --pilot
python scripts/action_query/dance_batch_features.py
python scripts/action_query/dance_batch_dataset.py --features
python scripts/action_query/dance_batch_features.py --review
python scripts/action_query/dance_batch_export.py --verify
```

如果从空目录创建全新批次，先运行 DANCE.md 的组合枚举与筛选，再执行 `python scripts/action_query/dance_batch_plan.py`。已有计划时无需重做。运动和特征生成均按编号跳过已写完的文件，先写临时文件再原子替换。重建已有舞谱时校验原始运动哈希，数值环境变化可能导致哈希不一致。特征生成保留至少 10 GiB 磁盘余量。中断后可重复运行对应命令。生成中可运行 `dance_batch_dataset.py --partial --features` 检查当前可用样本。更换代码、划分或编码器应使用新的 RUN 目录。

## 侧倾接入试验

```powershell
python scripts/action_query/dance_batch_fit.py --through 1 --probe
python scripts/action_query/dance_batch_fit.py --through 4 --evaluate
```

试验需要本项目此前保留的 F 检查点、roll_scale 训练与验证缓存、primitives 训练缓存，均不在舞谱归档中。用 11、23、37 三个种子各自的 F 权重启动。学习率 0.00012，AdamW，全程冻结视觉编码器。每个批量的前 6 个是相同的旧正反配对样本。后 4 个在对照组从旧基元数据中独立抽取，在实验组按打乱的顺序从本批新数据取出。只有前 6 个样本计算配对损失。两组训练步数与目标函数相同。

每阶段 256 步，四阶段共 1,024 步，每个种子的实验组按批次完整读过 4,096 个新窗口。每阶段存下模型与优化器，以便续跑。首阶段探针只看固定 48 个新 dev 窗口，最终比较固定步数的三个种子平均预测，使用全部 256 个新 dev 窗口以及原有 32 个验证窗口。test 划分只做文件和标签完整性检查，不用于挑选权重或计算模型指标。训练只写入 grid_trial，更新回放页需执行下方发布流程。对比同时涉及新动作和数据多样性，不能单独归因于数据量。

### 真人视频复核

在默认的 `dance_v3_4608` 批次完成四阶段训练后执行以下命令。复核集包括五段竖屏视频和黑裙遮挡视频。黑裙保留原始 852 × 480 全画幅，推理时按比例缩放并用模糊背景补齐竖屏输入。单独更新黑裙的八秒模型输出时可用 `python scripts/action_query/unified_real.py --grid --clip black`。首次生成全部版本的命令如下。

```powershell
python scripts/action_query/unified_real.py --grid
python scripts/action_query/native_review.py --roll8
python scripts/action_query/scale_real.py --compare
python scripts/action_query/scale_real.py --compare --adapt
python scripts/action_query/scale_video.py
python scripts/action_query/scale_video.py --adapt
python scripts/action_query/dance_batch_real.py --extract-missing
python scripts/action_query/scale_video.py --dance
python scripts/action_query/native_review.py --dance
python scripts/action_query/publish_dance_real.py
python scripts/action_query/scale_report.py
python scripts/action_query/dance_report.py
node scripts/action_query/check_dance_real.cjs
node scripts/action_query/check_scale.cjs
```

打开 `artifacts/action_query/knee/real_review.html`。金色实线显示舞蹈版，白色虚线显示上一版 F。两边均用三个种子平均，连续 8 秒窗口以 4 秒步幅重叠，最后一个窗口对齐尾帧。按原视频帧时间线性插值得到显示值。最大分歧按钮按原片可播放帧计算两版预测的绝对差。真人没有侧倾真值，分歧只能用于选帧。含其他动作的版本保留原来的下蹲、摆臂、偏航与俯仰。

逐帧数据位于 `artifacts/action_query/roll_scale/real_dance/*.csv`，依次为秒数、原版 F、同样续训 1,024 步的旧数据对照、舞蹈版。页面比较原版 F 与舞蹈版。合成验证结果保存在 `grid_trial/dev_4.json`。
