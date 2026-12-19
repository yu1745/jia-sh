# 舞蹈动作生成 V3

批量训练数据的划分、索引、读取与重建见 [V3 批量舞蹈样本](DANCE_BATCH.md)。

在仓库根目录用 torch_cuda 环境运行。输出目录为 `artifacts/action_query/dance/`，复核页为该目录的 `index.html`。离线双击即可使用。页面读取相邻的 MP4、抽帧图、海报和按脚步分组的轨迹文件。复制报告时应连同这些文件一起复制。

## 生成和回放

```powershell
python scripts/action_query/primitive_bank.py --mode odottemita --seed 807 --bpm 144 --eights 8 --video
python scripts/action_query/primitive_bank.py --mode kpop --seed 809 --bpm 120 --eights 2 --force steps=planted --force torso=slow_hip_sway --force arms=hip_gate --video
python scripts/action_query/primitive_bank.py --mode fusion --seed 811 --bpm 120 --eights 6 --interlude 3=jumping_jack --interlude 5=kneel --video
python scripts/action_query/primitive_bank.py --replay artifacts/action_query/dance/examples/809_0.json --out artifacts/action_query/dance/replay --video
```

生成舞谱需要项目中的 Rocketbox 骨骼、蒙皮和 Python 依赖。视频还需要本机 OpenGL 和 FFmpeg。使用不同的种子或输出目录保存多份结果，默认文件名按种子和样本编号确定。输出 JSON 保存每条轨道的参数、人体、视角、房间和检查结果。NPZ 中包含数值动作、关节轨迹、接触、拍位和 IK 求解后的标签。JSON 经 `primitive_bank.replay` 可直接回放。已有 V1 与 V2 舞谱保留各自的回放入口。

- `odottemita` 优先采样日式宅舞中的轻弹、应援、提膝、点地、脸侧手势和上举。
- `kpop` 优先采样韩舞中的胸胯隔离、快慢侧胯、胯画圈、八字、下沉反弹、身体波浪、甩臂和打点。
- `fusion` 开放跨风格重组。三种模式共用定点、转身和直线或斜向走位。
- `--force` 可独立固定脚步、躯干和手臂中的任意部分。所有可选名称见 `matrix.json` 的 `vocab` 字段。强制选择可以跨风格。
- `--interlude` 按从 1 开始的八拍编号整段换成腾空或跪起。可选 hop、jumping_jack、lateral_jump、forward_jump、half_kneel、kneel、sit_back。这些转换另计，不计入 8,211 种组合。
- 帧率固定 30，接受 80 至 160 BPM。用 `--eights` 保留完整的若干个八拍，省略时从完整舞谱中取固定长度的窗口，默认 8 秒。每个拍点按累计时间换到帧编号，避免逐段舍入累积误差。

## 组织动作

脚步、躯干和手臂分别从 `dance_steps.py`、`dance_torso.py`、`dance_arms.py` 取动作。每条轨道独立设置方向、幅度、重音和拍内速度。上身可相对脚步提前或滞后四分之一拍或半拍。慢速段可将较慢的手势重复两遍。在四个八拍的一组中，第三个八拍可重复第一个八拍的脚步和躯干并替换手势。预览编舞为原创示例。每种风格的动作选择是人为设计的先验。

支撑腿按固定落点求解，抬脚高度、脚尖和轨迹在离地段变化。改变手势时保留下肢和躯干运动，再做肩臂避让和接触检查。复用 V2 的支撑、鞋底与蒙皮检查，详见 [支撑动作生成](SUPPORT_STREAM.md)。输出轨迹由求解后的骨骼重新计算，不把手工输入的强度当作最终运动幅度。

在 `scripts/action_query` 下可以按以下方式持续生成或断点续接。

```python
import dance_score as dance
from primitive_stream import stream

# 独立编号的 8 秒样本，可分给多个消费者
rows = stream(42, start=0, workers=3, rank=0, mode="fusion")
row = next(rows)

# 同一演员、同一世界坐标系的连续表演
run = dance.continuous(42, "kpop", bpm=137, eights=2)
first = next(run)
second = next(run)
resume = dance.continuous(42, "kpop", bpm=137, eights=2, start=1,
                          origin=first["end_pose"])
```

## 验收与重新构建

```powershell
python scripts/action_query/check_primitives.py
python scripts/action_query/check_dance.py
python scripts/action_query/dance_review.py
python scripts/action_query/dance_matrix.py
python scripts/action_query/dance_traces.py
python scripts/action_query/dance_compare.py --dev
python scripts/action_query/dance_cover.py --rebuild --dev
python scripts/action_query/dance_cover.py --controls
python scripts/action_query/check_dance_bank.py --gpu
python scripts/action_query/dance_report.py
node scripts/action_query/check_dance_page.cjs
```

按顺序执行。组合枚举、轨迹打包和候选特征生成各用 3 个子进程。视频文字依赖 Windows 微软雅黑，页面检查使用 `work/node_modules/playwright` 和本机 Edge。手臂、躯干或脚步模板改变后需重新枚举、打包和生成候选数据，不能沿用旧编号对应的缓存。预览视频加了合成鼓点、标题和拍号，训练渲染直接读取室内 RGB。

1. 组合枚举按 21 种脚步、23 种躯干、17 种手臂取笛卡尔积。每组在 120 BPM 下生成一个完整八拍，至多尝试 8 次。第一次无错误且无警告的结果记入 `cells.json`。编号从 0 开始。用 `python scripts/action_query/primitive_bank.py --cell 123 --video` 在原人体上重建这一条。
2. 页面使用每秒 15 帧的三维关节预览。每段独立量化到 8 位并检查最大坐标误差小于 1 厘米。原本的 30 帧动作和训练标签不经这种量化。
3. 随机抽检覆盖三种模式和八档速度。每种模式另选 12 组，改变手势并比较骨盆、膝、脚、侧倾和拍位。连续动作按 137 BPM 检查 64 个八拍的接缝。长窗口检查与逐个八拍检查独立。
4. 比较脚本读取 `data/manifests/motions.json` 和本地 `work/sixh/motion/*.raw`。训练参考按 otaku 和 newkpop 目录分组。可选的 kpop 验证组使用 dev 划分。仅使用训练参考构造筛选目标和归一化尺度。剔除静止、腿部过伸、根节点突跳和高度异常的片段。
5. 用同一标准人体比较四秒片段的 19 个描述量。每项按训练参考的 P90 减 P10 归一化，并为分母设下限。取每个参考窗口到最近生成片段的均方根距离，先按单份 VMD 取中位数，再对文件取中位数。数值越小代表该组运动统计越接近。此指标不测动作先后顺序、节拍准确性、风格辨识或真人识别率。

## 按训练集缺口选样

`dance_cover.py` 将候选组合统一到同一具 01 号人体，重新检查后建立候选库。评估分别保留 128 个随机八拍和 128 个按训练集缺口挑选的八拍。逐步选取能使参考片段到现有样本的加权距离下降最多的组合。宅舞与韩舞等权，文件在各自舞种内等权，同文件的各个窗口等权。综合距离占一半，躯干、手臂和腿部各占六分之一。选择编号先写入 `cover_bank.json`，再读取留出组生成 `cover_result.json`。重新运行改变了动作或评分逻辑的版本时加 `--rebuild`。

```powershell
python scripts/action_query/primitive_bank.py --mode coverage --seed 2345 --count 2 --video
python scripts/action_query/primitive_bank.py --mode uniform_bank --seed 2345 --count 2 --video
```

两组都将相邻两个八拍拼为一个 8 秒窗口，每 64 个窗口用完 128 个选定八拍后重新洗牌。窗内动作不随演员重选改变。换人后再次检查落脚、穿插、角速度和重心，最多重选 32 次。两组用于固定样本数的对照。持续产生新动作参数时使用前三种自由生成模式。

## 本次验收

8,211 种组合中 8,180 种首次通过，31 种经过重采样通过。固定替换为标准人体后，8,204 个候选通过复查。长窗口另抽检 216 个，49 和 169 号出现持续倾斜警告。三种模式各 12 组手势替换检查均通过，腕部位置平均相差 46.1 厘米，骨盆、膝、脚和侧倾保持一致。

韩舞留出组包括 77 份 VMD 的 244 个窗口。表中为按文件汇总的中位距离，越小越接近。

| 生成方式 | 综合 | 手臂 | 躯干 | 腿部 |
|---|---:|---:|---:|---:|
| V2 | 0.396 | 0.216 | 0.266 | 0.312 |
| V3 韩舞自由生成 | 0.348 | 0.254 | 0.213 | 0.197 |
| V3 从组合库随机取样，32 组的中位数 | 0.358 | 0.233 | 0.235 | 0.203 |
| V3 按训练集缺口选样 | 0.336 | 0.204 | 0.223 | 0.175 |

固定筛选结果后，另用 32 个随机种子各抽 128 个候选。综合和三个分项的距离均低于各组对应值。该实验只改变随机对照，未更换 VMD 验证集或候选库。网页的“随机”列为单次固定对照，和这 32 组的中位数分开显示。

## 训练入口

```python
from primitive_train_stream import support_stream

samples = support_stream(seed=2345, mode="coverage")
try:
    spec, batch = next(samples)
finally:
    samples.close()
```

可选 `odottemita`、`kpop`、`fusion`、`coverage` 或 `uniform_bank`。单个窗口包含 240 帧，每四帧取一帧送冻结 V-JEPA。返回的 x 为 1 × 30 × 84 × 768，y 为 240 帧的骨盆侧倾角除以 25，另有拍位、膝盖、骨盆、六个支撑通道和腾空状态。V3 训练流跳过仍有警告的样本，不自动持久化特征。旧侧倾配对训练入口不变。

## 边界

这套系统面向单人舞，组合数不等于独立舞步或舞种数量。运动学和选定蒙皮区域的检查无法保证完整动力学合理、服装无穿插或动作自然。相邻八拍通常通过相近的收势衔接，尚不覆盖自由地板旋转、连续复杂翻滚、多人接触和道具。参考舞谱按目录近似分组，不能代替真人验证。
