# 舞蹈动作项目工程入口

[连续动作发现和冻结读出](outputs/temporal_v5/expand/README.md)记录 VMD 自监督教师、独立动作选片、数据规模和旧动作解释实验。[室内 C40 Pure 基准](outputs/temporal_v5/indoor/README.md)使用原 32 项监督，独立保存在 models/time-v5-c-pure-indoor。

[C40 纯动作扩容对照](outputs/semantic_v6/scale/README.md)比较 112 万、595 万和 1,999 万参数的动作网络，附五段本地回放。

[V6 C40 动作与独立朝向头](outputs/semantic_v6/README.md)包含留出评估、五段真人回放、推理命令和阈值分析。实验分支为 `models/semantic-v6-c40`。

当前集成分支是 `project/development`。这里管理源数据、生成程序、评分器、训练代码、实验配方和评估报告。模型实验见[四组消融报告](outputs/factorial_v5/README.md)，原始冻结版见[V2 复现文档](README.md)。保留原版推理入口和网页默认模型。

## 数据和代码在哪里

|路径|用途|版本管理|
|---|---|---|
|`data/vmd/`|VMD 原文件。按 catalog、initial、review、examples 和 generated 区分来源|本地 Git 保存完整二进制|
|`data/manifests/`|VMD 的 SHA-256、训练 ID、来源、划分与渲染配方|Git|
|`scripts/legacy/`|原 work 中的生成器、抓取工具、渲染模板和依赖锁文件|Git|
|`outputs/<实验>/`|原有程序入口、配置、小型评估报告与说明，保留旧导入路径|只纳入源码、配方、报告及原冻结权重|
|`tools/`、`versions/`|校验、布局、归档工具及版本对应的权重摘要|Git|
|`cache/features/`、`cache/render/`、`cache/runs/`|视觉特征、渲染中间结果、标签、训练工作目录|仅本机|
|`cache/legacy/`|历史散落的帧、数组和日志，在原位置保留同文件硬链接|仅本机|
|`data/local/`|真人数据、人物资产、配对动捕和复核材料|仅本机|
|`artifacts/checkpoints/`|按版本独立复制的新权重，SHA-256 登记在 versions|仅本机|
|`artifacts/pretrained/`、`artifacts/legacy/`|骨干模型和历史散落权重的硬链接及本地清单|仅本机|
|`work/`|旧程序兼容路径、依赖和原采集工作区|仅本机|

本轮收录 **2,247** 个 VMD 文件，按内容计 **2,079** 份。保留重复文件和原路径，便于追溯。`motions.json` 对应现有 1,008 个来源 ID，模型实际使用哪些窗口由每次实验的配方和清洗决定。收录不意味着可用于训练或允许再分发。保留来源清单中的用途限制，未确认部分继续作为待审数据。原有仓库已配置公开远端，本轮时间采样实验分支只在本机保存。已提交的 VMD 是真实 Git blob，无需 LFS。

旧入口通过 NTFS 目录联接或硬链接与新路径共用文件。目录联接的目标在本机使用绝对路径。不要对 work 和 cache 重复统计容量。部分历史目录还混有下载权重、手工数据和脚本，**不能整目录清空 cache 来释放空间**。`tools/index_local.py` 只登记现有散文件，硬链接不提供独立备份。新的版本权重是独立副本。历史的 `outputs/semantic_proto/best.pt` 随原冻结版一直在 Git 中。

## V5 时间采样和动作专训

本轮本地实验分支为 `experiments/vjepa-temporal`。[四组采样报告](outputs/temporal_v5/README.md)与[动作监督对照](outputs/temporal_v5/motion/README.md)分别比较视觉时间布局和训练目标。模型快照为 `models/time-v5-{a,b,c,d}`。无后缀是联合版，`-no6` 保留动作、朝向及掩码恢复，`-pure` 仅输出 32 项动作。模型未覆盖之前的默认入口。

## 版本定位

|本地分支|对应内容|
|---|---|
|`main`、`models/semantic-v2`|原 `semantic-v2` 标签所指的首个可用冻结版|
|`research/motion-bridge`|动捕与真人配对实验|
|`models/jepa-hi`|高分辨率视觉编码器微调|
|`models/semantic-v3`、`models/semantic-v4`|组合动作、胸胯隔离和评分器清洗|
|`models/v5-long`、`models/v5-balance`、`models/v5-clean`、`models/v5-expand`|V5 训练时长、平衡、清洗与数据扩展|
|`models/v5-views`、`models/v5-four`|背面版本和加入左右侧面的四机位版本|
|`models/semantic-v5`|本次对照使用的 four 快照。原开发集选型仍为 views，见[选型记录](outputs/semantic_v5/selection.json)|
|`models/v5-repeat`、`models/v5-random360`|历史重复样本与随机机位对照|
|`experiments/local-torso`、`experiments/resnext-probe`|局部躯干和编码器探测实验|
|`experiments/factorial-v5`|四组消融的完整结果|
|`experiments/factorial-v5-{vj,rx}-{geo,sem}`|四组对应的权重快照，vj 为 V-JEPA，rx 为 ResNeXt|

历史分支按现存源文件和权重补建，不能证明是各次开训时的逐字代码。早期代码可能共用同一训练入口，不同配方以分支及版本清单区分。Git 切换分支不会自动切换未跟踪的本地权重。通过 `git show models/v5-four:versions/v5-four.json` 查看绑定。V2 的原始标签早于新目录布局，其清单在集成分支。训练运行时避免切换工作目录内的分支，尤其是旧标签。

## 校验现有工作区

在项目根目录运行 PowerShell。使用项目原有 Miniforge 环境和 Node 依赖。

```powershell
conda activate torch_cuda
./tools/layout.ps1 -Check
python -B tools/check_project.py --deep --local
git status --short
```

基础检查会读取 Git 索引，拒绝数据缓存、媒体和未获豁免的权重。`--deep` 把每个 VMD 的文件头、大小、SHA-256 和实际 Git blob ID 对齐。`--local` 检查旧路径、分支入口和本机归档权重，适用于本机完整环境。仅克隆源码的机器可去掉 `--local`。测试结果见[实验报告](outputs/factorial_v5/README.md)。

## 恢复路径和导入新增数据

在干净的 Windows NTFS 副本中运行以下步骤。生成器中的相对路径延续历史约定，应从其 work 兼容入口调用。已有内容冲突时工具会停止，避免覆盖。

```powershell
./tools/layout.ps1 -Initialize
python -B tools/sources.py restore
# 需要渲染且尚未安装 Node 依赖时，使用 work/package-lock.json 安装
npm ci --prefix work
./tools/layout.ps1
python -B tools/check_project.py --deep
```

这会恢复 VMD、生成脚本、相对路径清单和旧入口。单独的 Git 副本没有真人视频、人物资产、外部权重、动捕、特征缓存和新版本检查点。复跑训练还需按相应实验说明准备本机资产。已有冻结库可以按 [V2 的隔离流程](README.md)恢复 V2，不要直接覆盖现有实验目录。

新增 VMD 时，先放入 `tools/vmd_library.py` 的 MAP 所列采集入口，完成授权和选样后再更新本地来源清单。以下命令重建清单并检查暂存内容。VMD 应当作为不可变原件，修改动作时另存新文件。

```powershell
python -B tools/vmd_library.py ingest
python -B tools/sources.py export
git add -- data/vmd data/manifests scripts/legacy
python -B tools/check_project.py --deep
git diff --cached --stat
```

`tools/sources.py export` 只同步历史入口的源码、模板和指定配方。新程序优先放在 `scripts/` 或 `tools/`，把数组写入 `cache/`，模型写入 `artifacts/`。`tools/layout.ps1 -WhatIf` 可预览旧目录迁移，迁移时先让使用这些路径的任务结束。

## 新建一次模型迭代

从集成分支创建新分支，使用独立输出目录。下面的名称和文件路径是示例，训练和评估结束后再制作清单。快照工具不会覆盖已经登记的版本或不同内容的权重。

```powershell
git switch -c models/semantic-v6
python -B tools/snapshot.py semantic-v6 models/semantic-v6 scripts/train_v6.py artifacts/runs/v6/best.pt
git add -- scripts/train_v6.py versions/semantic-v6.json
python -B tools/check_project.py
git commit -m "Record semantic V6 training source and checkpoint identity"
python -B tools/check_project.py --local
```

使用 `git branch --list "models/*" "experiments/*"` 浏览版本。版本分支记录代码、配置和权重摘要。模型权重仍需从本机 `artifacts/checkpoints/<版本>/` 读取。
