# 连续动作属性 v1

当前主线只研究旋转。先提取中间表示，暂不决定最终角度采用分类还是回归。位移另立光流、小模型和 Pose 分支，当前未实现，也没有共享损失。此次没有训练模型。

打开 [交互回放](motion.html) 可查看四段 6 秒动作，点击播放或拖动时间轴。正视和侧视使用以髋为中心的原骨架，仅用于查看。回放图显示四舍五入的角度。另见 [体型预览](avatars.jpg)、[体型检查](rig_check.csv)、[动捕数据源](../mocap_sources.md)。

## 交付格式

缓存位于工作区 work/attributes_v1，每个动作一份 NPZ。index.json 记录动作 ID、原划分、保留帧数和轨道可用性。沿用 lexicon 的原始有效帧和 01 骨架，共 1,082 支 VMD，4,644,360 帧，30 fps。训练 947 支，开发 70 支，测试 65 支。原有筛选包括异常位移、静止等规则，本轮没有重新定义筛选或生成跨人体重复训练集。

每个 NPZ 包含 state、speed 两个 [T,59] float32 矩阵，对应布尔掩码 valid、speed_valid，以及 names、groups、units、frame、fps、version。没有全局坐标、精确关节位置或旧六轴真值。方向信息仍然保留了较详细的局部肢体姿态。这里是可解释的候选属性，尚未经过 Transformer 编码。实际训练可按组选择，避免要求视觉编码器精确重建所有通道。

| 分组 | 维度 | 含义 |
|---|---:|---|
| trunk | 7 | 躯干相对髋部水平朝向的前倾、左倾、直立分量，肩线与髋线倾斜，肩髋水平扭转的正余弦 |
| relative | 10 | 胸相对骨盆、头相对胸各 5 维，分别是 pitch 及 yaw、roll 各自正余弦 |
| left_arm、right_arm、left_leg、right_leg | 32 | 每肢两段骨骼的向上、向外、向前分量，肘或膝屈曲角，等骨长伸展比例 |
| whole | 6 | 上臂、大腿、肩到腕、髋到踝的双侧夹角，双膝弯曲的较小角，左右上臂抬高分量差 |
| view | 4 | 髋向、肩向各自的水平朝向正余弦。仅此组随绕竖直轴整体转身而变 |

角度用弧度，分量或比例无单位。前倾和左倾用躯干单位向量在对应轴上投影的反正弦，结合直立分量区分倒置。腰部用骨盆逆旋转乘以胸部旋转，和身体相对地面的倾斜不同。左、右指舞者自身。肘膝伸直为 0。三轴相对旋转按 Ry Rx Rz 解释。肩线或髋线接近竖直、相对欧拉角奇异、缺少骨骼等情况按通道屏蔽。未提供相对旋转时整组 relative 为空，仍可使用其余 49 维。时间差分为每秒变化率，周期量在正余弦空间差分。首帧、帧号中断、前后帧任一无效时速度不可用。无效值填 0，必须读取掩码。生成连续窗口要检查 frame 连续性。

## 使用

在项目根目录的 torch_cuda Conda 环境运行，另需项目已有的 Node、Three.js 和本机 Rocketbox。默认 VMD 路径复用原有 87 通道采样器与骨架求解器。VMD 脚 IK、手工关键帧和骨架重定向的误差仍在。批量入口仅用于本项目已经登记的旧划分。

```powershell
python outputs/attributes/extract.py --input outputs/samples/3.vmd --avatar p017 --output work/attributes_v1/demo_p017.npz
python outputs/attributes/extract.py --batch
python outputs/attributes/test_attributes.py -v
python outputs/attributes/inspect_motion.py
python outputs/attributes/proportions.py
python outputs/attributes/check_rigs.py
node outputs/attributes/preview.cjs
```

动捕入口同样用 --input 传入 NPZ。需有标量 fps 与 joints[T,12,3]，按肩、肘、腕、髋、膝、踝排列，每部位先左后右。也接受已经做完正向运动学的 SMPL 22 关节 [T,22,3]，没有直接解析原始 BVH 或 SMPL 参数。可选 frame[T] 和腰、头相对旋转矩阵 waist、head [T,3,3]。坐标需先对齐，正面站立时 +X 指舞者左方，+Y 向上，+Z 朝观察者，单位统一。缺失坐标用 NaN。相机发生旋转时要用外参对齐视角，当前没有对未标定相机自动估计方位。动捕接口仅做了合成数组验证。

## 人体和检查

[Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) 取项目已有的 0943055db6ec570bcef9f2c8b41c9e5467c808f9 版本，许可在 work/rocket/LICENSE.md。新增 11、12、13、14、15、17、m01、m04、m08、m12。下载器 avatars.py 核对 Git 对象哈希，导出使用 Blender。06、10、16 均排除。18 个基础模型只有两套四肢骨长组合。

proportions.py 从 8 个基础模型生成 64 个可复现的蒙皮 GLB，位于 work/rocket/procedural，比例记录在同目录 index.json。调整四肢、躯干、肩宽、髋宽和躯干厚度，并更新关节静止位置、顶点、法线和逆绑定矩阵。变体的渲染、片段和原型需按同源分组，不能当独立真人。比例来自手设范围，没有拟合真实人群分布。未接入旧的训练渲染调度。

check_rigs.py 在开发集取 12 支舞各 120 帧，82 个模型均可解算骨架。按上下臂和大小腿平均骨长保留到 0.01 mm 共 66 种组合。64 个变体相对 01 的平均差异为前倾 1.33°、侧倾 0.36°、肩向 0.56°、髋向小于 0.001°。这是同源驱动下含 IK 的描述差异，不能当作视觉推理误差。只抽样渲染了静止姿态，没有验证所有极端动作下的衣服穿插或滑脚。

7 个检查覆盖关节角、相对旋转、跨 ±180°、缺失点、帧断点、SMPL 数组、VMD 与缓存一致性、整体平移和尺度变化。在 1 号 VMD 的 6,251 帧上叠加随机三轴平移，位置派生属性和速度最大差异为 0。整体绕竖轴旋转时除 view 外保持不变。相对旋转来自骨骼轨道，不依赖根平移。
