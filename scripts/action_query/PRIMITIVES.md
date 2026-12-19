# 持续动作生成与侧倾实验

第三版以日式宅舞、韩舞和混合编舞为目标。动作组合、八拍回放、覆盖评估和训练流见 [舞蹈动作生成](DANCE.md)。

第二版新增了同一人体连续生成、脚掌和膝盖与手掌交替支撑、腾空以及跨段世界坐标传递。用法和验收范围见 [支撑动作生成](SUPPORT_STREAM.md)。省略 `--mode` 仍使用第一版配对实验。

在仓库根目录执行，使用 torch_cuda 环境。生成动作需要 Rocketbox 骨骼和现有项目 Python 依赖，渲染需要本机 OpenGL 和 FFmpeg。训练读原版冻结 V-JEPA、既有 roll8 缓存和基准检查点。结果目录为 artifacts/action_query/primitives 和 artifacts/action_query/roll_scale，缓存位于 cache/action_query 对应子目录。复核页为 roll_scale/report.html。

## 试用

```powershell
python scripts/action_query/primitive_bank.py --seed 2635 --seconds 24 --count 2 --video
python scripts/action_query/primitive_bank.py --seed 120 --force steps=turn --force L=wave --force R=rest --force roll=echo --video --pair
python scripts/action_query/primitive_bank.py --replay artifacts/action_query/primitives/examples/2635_0.json --out artifacts/action_query/primitives/replay --video
python scripts/action_query/check_primitives.py
```

每条样本保存可编辑 JSON 动作谱和压缩 NPZ。motion 是 30 FPS 的 [方向数,帧数,87] 骨骼控制序列。roll、shoulder_roll、knee、pitch、twist 为求解后的角度，pelvis、hands、feet 为位置。生成器按任意长度的动作谱一次求解，渲染器每 240 帧绘制一批，尾部不足一批时回切。视频只预览配对的第一条。相同种子、编号、脚本版本和配置可复现。修改生成库后优先使用原有 JSON 回放，归档最终解算结果请保留 NPZ。

## 无限采样

在 scripts/action_query 加入模块路径后，可按需求拉取独立样本，不指定数据集长度。单条样本的帧数固定在生成前给定，最少 34 帧。流中相邻样本独立，需要连续舞段时应生成一条长谱。不同 worker 的 rank 取 0 到 workers−1，保持 seed、start 和分片数一致。

```python
from primitive_stream import stream, event
from itertools import islice
forces = {
    "steps": [event("walk", 0, 120, cycles=2), event("turn", 120, 240)],
    "L": "overhead", "R": "waist_sweep",
    "roll": [event("curve", 0, 240, points=[0, .8, -.6, 0, .3, -1, 0])]
}
for row in islice(stream(42, start=0, workers=3, rank=0, forces=forces), 10):
    print(row["plan"]["index"], row["labels"][0]["roll"].shape)
```

训练可直接消费 primitive_train_stream.input_stream，每次取得一对动作谱与池化后的视觉特征，内存不随已取样数增长。调用方负责停止迭代，完成后调用 close。建议一张 GPU 只开一个视觉编码器。主实验为可重复的固定预算对照，冻结了有限样本和划分。不会在后台无限写磁盘。

## 动作谱

- steps 管理支撑、脚步与朝向。walk、turn、arc 跨事件保留位移与朝向。其余步法抬脚后回到当前站位。
- L 和 R 各自控制肩、上臂、肘、腕，可独立、同步或交替。13 种脚步与 14 种单臂动作的具体名称见 primitive_steps.OPS、primitive_arms.OPS。
- descent、shift、roll、twist、pitch、lean、chest、nod、look 分别控制下沉、横移、骨盆侧倾、转胯、俯仰、上身侧倾、胸部转向、点头和转头。曲线支持正弦、强调、保持、反相、单次、回弹、加速、静止与自定义控制点。曲线为归一化输入，实际结果受活动范围和支撑限制。
- 同一轨道内事件首尾相接，start 含首帧、end 不含末帧，每周期至少 32 帧。不同轨道的事件边界独立。方向 ±1、cycles 为 1 或 2，步法强度 0.35 到 1。每条事件可单独指定种子。
- plan.layers 支持额外局部关节旋转。例子为 [{"joint":"head","keys":[[10,0,0,0],[34,0,18,0],[72,0,0,0]],"fade":5,"weight":1}]。每行依次为帧、局部 XYZ 欧拉角度，四元数球面插值、淡入淡出，按顺序叠加，支持部位见 JOINTS。
- 扩展脚步或手臂时追加 OPS 和求解器，并为组合切换补测。新增标量轨道时补充 LIMITS 及 compile_score 的物理映射。更改采样规则要更新版本、重新审图并隔离旧缓存。
- 质检使用求解后骨骼检查足部可达性、滑动、重心偏离、过折、突变和部分躯干穿透。警告保留，拒绝项按确定性种子重抽。连续失败会抛错，不会偷偷用空动作替代。没有做完整动力学、手指与服装碰撞、地面接触、特技或道具约束，不能保证覆盖任意人体动作或所有组合自然。

## 实验复现

先在 artifacts/action_query/roll_scale 下创建 steps、squat、arms 子目录，如已有缓存则使用同版脚本。单卡顺序执行以下命令即可。每次审图后再继续。

```powershell
python scripts/action_query/combo_steps.py
python scripts/action_query/combo_squat.py
python scripts/action_query/combo_arms.py
python scripts/action_query/scale_fit.py B
python scripts/action_query/scale_data.py --audit
python scripts/action_query/scale_data.py
python scripts/action_query/scale_quality.py
python scripts/action_query/scale_fit.py C D
python scripts/action_query/scale_eval.py
python scripts/action_query/primitive_check.py
python scripts/action_query/primitive_bank.py --audit
python scripts/action_query/primitive_bank.py --features
python scripts/action_query/primitive_train_stream.py --review
python scripts/action_query/primitive_train_stream.py
python scripts/action_query/primitive_transfer.py
python scripts/action_query/scale_real.py
python scripts/action_query/scale_real.py --compare
python scripts/action_query/scale_video.py
python scripts/action_query/scale_real.py --compare --adapt
python scripts/action_query/scale_video.py --adapt
python scripts/action_query/scale_report.py
node scripts/action_query/check_scale.cjs
```

A 为原版 GridRoll，B、C、D 从种子 11、23、37 独立初始化，各用 224、1120、2240 窗，预算为 3000、3000、6000 步。C 是 D 的固定子集。旧验证集每 75 步选权重，D_best3000 只在前半程中选择。原验证集未包含新增组合。B 重跑的第 600 步与原 A 有轻微数值差异。相对原始训练，新增数据使用了不同动作规则和采样渲染，四个边缘像素改由相邻背景反射填充。规模和分布影响不可完全分离。

B/C/D 的 JSONL 里每 100 步记录训练样本 MAE、验证 MAE、路径长度比及各层统计。layers 数组依次为裁剪前梯度 L2、相对初始化的 L2 位移、本步真实更新 L2、绝对梯度小于 1e-8 的比例。路径长度按每步全参数净变化 L2 求和再除以距初始化 L2。train_probe 固定为原训练集前 32 窗，不能代表扩充后训练集总体。

E、F 从同一个 D 最佳状态使用新优化器训练 450 步，学习率 0.00012。E 抽 D 的数据，F 每批五对中改两对来自独立基元流。测试用不同人体和种子，保留全程中立对。所有误差按帧统计，区间以同一个基础动作的两条方向合并为一个抽样单元。真人视频比较 E 与 F、A 与 D，不参与训练和挑选权重。
