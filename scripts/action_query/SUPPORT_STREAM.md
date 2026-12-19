# 持续生成带支撑的动作

在仓库根目录用 torch_cuda 环境执行。需要本机 work/rocket 中的人体，预览使用当前原生 OpenGL 室内渲染器和 FFmpeg。生成骨骼不依赖 VMD、RTMPose 或 V-JEPA。

## 直接试用

```powershell
python scripts/action_query/primitive_bank.py --seed 8001 --mode "turn,tripod,lateral_jump" --seconds 18 --video
python scripts/action_query/primitive_bank.py --seed 532 --mode mixed --seconds 24 --count 4 --video
python scripts/action_query/primitive_bank.py --seed 842 --mode floor --seconds 12 --video
python scripts/action_query/primitive_bank.py --replay artifacts/action_query/primitives_v2/examples/8001_0.json --out artifacts/action_query/primitives_v2/replay --video
```

生成器在 artifacts/action_query/primitives_v2/examples 下写入 JSON、NPZ 和可选的 MP4。相同目录中相同种子和样本编号会覆盖，保留多种方案可指定不同的 `--out`。JSON 保存动作谱、外观、机位和质检结果，回放时重新求解。跨版本保存精确动作请保留 NPZ。第一版的配对侧倾实验和 `--force` 仍在不指定 `--mode` 时运行。

## 两种流

需要同一人体连续运动时，用 continuous。返回的每一块都保留上块的世界位置与偏航角。默认一块 240 帧，每块首尾均回到双脚站姿。中途不需要按 8 秒切分，在块内可以走动、转身、落膝、做不同的手撑动作和起身。选择更长的 frames 可减少经过双脚站姿的次数。只保留当前块和末状态即可持续生成，渲染预览按整条谱设置固定取景。分块各自渲染不会自动保证跨块相机一致。

```python
# 从 scripts/action_query 导入
from primitive_v2 import continuous
from itertools import islice
motion = continuous(142, frames=480)
for i, row in enumerate(islice(motion, 60)):
    print(row["plan"]["index"], row["motion"].shape, row["end_pose"])
resume = continuous(142, frames=480, start=i+1, origin=row["end_pose"])
```

需要训练用的独立样本时，用 `primitive_stream.stream(142, mode="mixed", workers=3, rank=0)`。每个 worker 的 rank 应不同，样本编号等差分配。每个编号独立选择人体、比例、相机和室内场景。默认训练使用 01、03、05、07、08、09，留出使用 02、04，02 的服装在落膝时无法稳定贴地，地面动作留出只用 04。连续流会预先选定能做地面动作的人体。

## 定制动作

- mixed 按时长预算抽取一组动作。也可以逗号分隔指定多个动作。每段有最短过渡时间，过短会报出所需帧数。
- 直立动作包括 dance 和第一版的 13 种步法。上身仍可在嵌套 score 中独立编辑左右臂、转胯、侧倾、俯仰、胸部和头部曲线。走动、转身或弧线步留下的世界变换会作用于后续躯干、脚、膝、手的目标。
- hop、jumping_jack、lateral_jump、forward_jump 管理下沉、蹬地、腾空、落地和回位。腾空区间的根节点服从重力抛物线。身体各段的近似重心另行校验。
- half_kneel、kneel、sit_back、tabletop、rock、tripod、floor_flow 是常用路径。floor 在可达支撑状态之间采样，预留起身时间，可以重复或逆向转移。地面段会根据腿长、肩腕距离、鞋底和膝部蒙皮重算高度。非支撑手可以前伸或侧伸。
- 每段可编辑局部时间表。start 包含首帧，end 不含末帧，knots 的帧号相对本段。地面和跳跃段的 roll 控制期望强度、周期数和相位，双膝固定时根据横向移动和股骨长度解算侧倾。最终标签根据实际骨骼重新计算。

下面的自定义动作从单膝到双膝，两手着地后依次单手前伸、另一手侧伸，随后后坐起身。用相同的支撑状态可以构建多条路径。

```python
from primitive_bank import spec, replay
from primitive_v2 import score, compile_plan, floor, rand, v1
p = score(55, 1, 420, "floor")
part = p["phrases"][0]
path = "stand half kneel table reach_R table open_L table kneel sit kneel half stand".split()
part["knots"] = floor.itinerary(path, 420, rand(82))
part["arms"] = {s: [v1.event("rest", 0, 420)] for s in "LR"}
row = compile_plan(p, v1.appearance(55, 1))
again = replay(spec(row))
```

保持手撑前后使用放松的入姿。新增支撑动作需要同时配置目标、过渡时间和允许的支撑边。脚、膝和腕的目标是世界空间的骨骼原点，单位为米。非接触时目标为 NaN，腾空由单独的 air 布尔数组声明。渲染时保留生成器求出的高度，并按实际鞋底、双膝和双掌位置投影接触阴影。

## 训练入口

`primitive_train_stream.support_stream` 在 GPU 上取 8 秒内 4 抽 1 的 60 帧 RGB，用现有冻结编码器输出单样本 x，形状为 1 × 30 × 84 × 768。y 是 240 帧的侧倾角除以 25，同时输出膝盖、骨盆、腾空和六个布尔支撑通道。通道顺序为左脚、右脚、左膝、右膝、左手、右手。调用方负责 close，不默认持久化特征。该入口输出单样本，不能把相邻两条视作同一动作的正反侧倾对。原配对训练仍使用 input_stream。

## 复核和限制

```powershell
python scripts/action_query/check_primitives.py
python scripts/action_query/primitive_contacts.py
python scripts/action_query/check_support_stream.py
python scripts/action_query/support_review.py
```

检查脚、膝、腕支撑与腾空互斥、落点误差、滑动、关节折叠、手臂接近躯干或大腿、重心偏离、腾空轨迹以及实际蒙皮的地面间隙。生成遇到不合格样本会按相同编号和下一尝试序号重采样，默认最多 32 次。检查输出 audit.json 和 scores.json。预览生成 3 段双视角视频合辑 duet.mp4、随机抽检 sample.mp4 和抽帧图片。抽检以固定种子选择，与训练缓存分开。

支撑判断依赖运动学、简化重心和身体几何，蒙皮检查覆盖鞋、膝和手等选定区域。不能保证关节力矩、摩擦、全部自碰撞或与场景家具的碰撞正确。连续流没有场地边界规划。当前没有翻滚、仰卧、道具交互或双人接触求解。样本可持续生成，动作范围受现有状态图和关节控制约束。
