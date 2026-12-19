# 五动作组合实验

输入 224×384 RGB、30 fps、20 帧。冻结原始 V-JEPA 2.1 ViT-B/16，使用第 12 层末端特征，10 个时间步各 336 个空间格。只预测每段五个程序化幅度，取值 0–1。没有逐帧动作方向、六轴或真人监督。

每对样本重复使用相同相机、人物、灯光、背景、周期及相位，右侧仅增加一个非零动作。扭胯为骨盆绕竖轴旋转，单侧最大 40 度。下蹲通过降低骨盆最多 19 厘米触发腿 IK。摆臂控制上臂抬起和摆动，弯腰控制上身前倾 45 度，挺胸用胸椎相对后伸 32 度近似。幅度是生成器参数，非精确动捕。各动作周期 13–19 帧。旧背景接地不真实，局部手臂可能出画。

训练 480 对、开发 60 对，覆盖静止、单动作及全部双动作。已见外观和未见外观各测 120 对，左边为两个动作，右边为三个动作。全部十种三动作组合均未参与训练。两组测试随机波形不同，不能将误差差额直接归因于换人。固定留出人体 02、04。每六对共用一套机位和外观。

四组均有五个可学习的 128 维空间查询和相同参数量。A/C 将五路空间读取均值合并，时序网络共享单路表示。B/D 各路分别通过参数共享的三层时序 Transformer，各自只读取对应的输出维度。所有组使用时间均值和标准差回归幅度。C/D 额外加 0.5 倍配对预测差与标签差的均方误差。随机种子 11、23、37，每步 12 对，400 步，每 50 步按开发集 MAE 选点，最后平均三次预测。开发集平均最优 MAE 用于选择默认组。

项目根目录执行，使用 torch_cuda、已有渲染资产、ffmpeg、原版 V-JEPA 及本机历史实验依赖。缓存位于 cache/action_query/v1，权重、复核页和指标位于 artifacts/action_query/v1。变更生成器或训练配置需使用新版本目录。训练前先检查 audit.jpg。

~~~powershell
python scripts/action_query/generate.py
python scripts/action_query/audit.py
python scripts/action_query/train.py
python scripts/action_query/report.py
python scripts/action_query/review.py
node scripts/action_query/check.cjs
python scripts/action_query/predict.py input.mp4 output.csv --model D
~~~

推理按 30 fps 滑窗，步幅 10 帧，只输出完整窗口中心时间和五个幅度。横屏会补边。复核页内的预测来自原始 RGB，压缩视频直推可能有差异。

## V2 组合泛化

先按上文生成 V1 缓存，保留前 960 段。以下命令从仓库根目录运行，结果位于 artifacts/action_query/v2。模型选择按开发集 MAE，每个种子独立选取检查点，测试采用 11、23、37 三个种子的平均预测。

~~~sh
python scripts/action_query/torso.py
python scripts/action_query/expand.py
python scripts/action_query/audit_expand.py
# 人工检查 audit.jpg 后继续
python scripts/action_query/train_expand.py
python scripts/action_query/train_expand.py --long
python scripts/action_query/score_expand.py
python scripts/action_query/diagnose.py
python scripts/action_query/review.py --large
node scripts/action_query/check.cjs --large
python scripts/action_query/predict.py input.mp4 output.csv --long --model D
~~~

训练 2880 段，仅含静止、单动作及双动作。开发 192 段，测试在熟悉人体和新人体上各 384 段，配对保持镜头和动作相同。开发用 2 种三动作组合，测试用剩余 8 种。下表只统计新人体 02、04 的 192 段三动作样本，串扰则用对应双动作样本作为参照，统计添加一个动作后其余四项预测变化的平均绝对值。幅度范围 0–1，micro F1 阈值 0.25。

| 模型 | 步数 | MAE | F1 | 串扰 |
|---|---:|---:|---:|---:|
| A 共享 | 400 | .1468 | .8550 | .0773 |
| B 独立查询 | 400 | .1318 | .8746 | .0422 |
| C 共享加配对差分监督 | 400 | .1443 | .8579 | .0802 |
| D 独立查询加配对差分监督 | 400 | .1324 | .9054 | .0496 |
| A | 1200 | .1111 | .9074 | .0818 |
| D | 1200 | .0769 | .9576 | .0365 |

1200 步仅测 A、D，无法拆分两项改动各自的贡献。D 的跨人体差异仍为 .0459。胸椎后伸用 Spine2 相对后旋定义，与 Spine1 前倾在全局角度上会抵消，不能代表所有挺胸动作。两者同时激活时胸椎后伸 MAE 为 .280，单独与其他非弯腰动作组合时为 .151。仅验证合成数据，不能据此推断真人表现。
