# Grid5 五项独立预测

回放入口为 [真人回放](../../artifacts/action_query/knee/real_review.html)。[黑裙 79 秒](../../artifacts/action_query/knee/real_review.html?clip=black&t=79) 可以切换原取景与固定竖裁。图表和测试值见 [本地报告](../../artifacts/action_query/grid5/report.html)。

## 输入与输出

沿用 [批量舞蹈样本](DANCE_BATCH.md) 的原始 V-JEPA ViT-B/16 权重和固定特征。8 秒内把 240 帧按步幅 4 采到 60 帧，按两个连续采样帧组成一个时间位置。24 × 14 的空间网格做 2 × 2 平均池化，留下 30 × 84 × 768 个数值。每个下游网络把 84 个空间位置融合为每时刻 128 维，拼接去时间均值的特征后再投影。两层四头 Transformer 在 30 个时间位置上使用双向全注意力。每个位置预测 8 个时间偏移共 240 帧。实时应用需考虑未来帧和窗口延迟。

网络之间只共用视觉特征。俯仰、侧倾、下蹲、摆臂各 673,576 个可训练参数，偏航 674,608 个。每种输出取三个种子 11、23、37 的平均值。每个模型训练 2,048 步，检查点按开发集分项选择。侧倾从舞蹈版 1,024 步权重继续训练，其余从头训练。未恢复独立扭胯和弯腰输出。未用真人做监督。

## 标签和损失

- 取最终骨盆旋转矩阵的前向轴 f。俯仰为 atan2(−fy, hypot(fx, fz))，正为骨盆前倾，负为后倾。上身单独弯腰保持骨盆标签不变。送胯及绕胯时配合骨盆翻转与平移，纯平移本身没有附加角度。旧 motion 文件里的 pitch 记录躯干倾角，单列为诊断，不进损失。
- 偏航为 atan2(fx, fz) 减去相机方位。学习正弦和余弦两个通道，约束单位长度。三个模型的方向向量以及相邻时间窗的方向均用圆周平均合并，误差按最短圆弧计。
- 侧倾取左右髋连线与水平面的夹角，左髋高为正。
- 下蹲沿用双膝定义。较小膝屈曲占 65%，较小大腿倾角占 25%，高度占 10%。按人体参考姿态归一化，以 35° 到 80° 双膝弯曲作门控。深蹲允许抬脚，空中和有膝或手支撑的动作标为 0。推理时没有外加门控。
- 摆臂取相对胸廓的上臂方向。以当前帧前 9 帧和后 10 帧组成局部窗口，两侧分别求最大角距后取平均，74° 饱和。它刻画局部运动幅度，持续举手与不断摆臂有区别。
- 俯仰的训练量为角度除以 40°，侧倾除以 25°。加权均方误差之外，俯仰和侧倾拟合相隔 6 帧的增量并轻微惩罚单帧波动。对于原始分数相同的受控配对，再监督预测差与目标差，包含只弯腰两边俯仰为 0 的对照。其余三项用 8 帧增量。各项损失见 grid5_model.py，数据和标签见 grid5_data.py。

## 数据和结论边界

原舞蹈 4096 / 256 / 256 个窗口分别用 6 / 1 / 1 个互不重叠的人体。配对源自各自集合的动作计划，在足部约束求解前改变曲线并重新检查接触、穿透和动作连续性。额外 192 / 32 / 32 对，每对保持场景、步法、人体和相机设置，共 384 / 64 / 64 个变体。配对共享基础动作，不能当作完全独立的新舞。每批抽 8 个原舞蹈和 2 对新动作，侧倾另加一对旧样本，取自 2240 个训练窗口。俯仰对照用 12 段原舞蹈，同步数同初始化。对照同时改变补样与配对项，不能分离两者的贡献。

对照文件 comparison.json 只比较同一次完整渲染的 32 个普通窗口和 16 对专项。旧 V4 读取完整视频，旧 Unified 和新模型读取其中的每四帧之一。旧侧倾使用上一版舞蹈权重。由于训练目标也不同，衡量的是各系统对当前需求的适配。按普通窗口或专项配对整体重采样 5000 次，bootstrap 数组依次为旧误差减新误差及 95% 区间端点。test.json 覆盖全部 256 个普通窗口和 64 个专项窗口，来自直接采样渲染的缓存。两种渲染有微小差异，数值不应直接拼到同一对照表。

固定阈值 0.5 下，常规对照中下蹲精确率提高，召回率下降。俯仰补样在专项更好，在常规集比只用原舞蹈的同架构对照略差。黑裙固定裁切由整段画面的非黑区域和已有叠加层轨迹的髋部中位横坐标决定，固定为 244 × 418，左上角为 (336, 62)。它在约 79 秒出现接近背面的偏航误判，仅列为实验。旧偏航和俯仰来自历史推理，部分视频的取景也不同。真人无角度真值。

## 本机复现顺序

在仓库根目录使用 torch_cuda 环境。需要已完成的舞蹈库、上一版侧倾与回放、原始视觉权重、旧 V4 和 Unified 权重。新缓存跟随 work/local-cache.json 的 dance_grid5_v1 路径。数据审阅看 pairs.jpg 和 dance.jpg。训练默认使用 CUDA Graph，可用 --eager 调试。已完成的种子自动跳过。缓存按版本复用，变更标签、模型或配对定义后需使用新版本目录和签名。

```powershell
python scripts/action_query/grid5_data.py
python scripts/action_query/grid5_pairs.py --qa
python scripts/action_query/grid5_pairs.py
python scripts/action_query/grid5_fit.py
python scripts/action_query/grid5_eval.py
python scripts/action_query/grid5_reference.py
python scripts/action_query/grid5_eval.py --compare
python scripts/action_query/grid5_framing.py
python scripts/action_query/grid5_real.py
python scripts/action_query/native_review.py --grid5
python scripts/action_query/native_review.py --focus
python scripts/action_query/grid5_report.py
python scripts/action_query/publish_dance_real.py
node scripts/action_query/check_dance_real.cjs
```

训练日志、模型和逐帧输出均在 artifacts/action_query/grid5 下。每个 real/*.csv 前六个预测通道依次为俯仰、偏航、侧倾、下蹲、摆臂和只用原舞蹈的俯仰对照，后五列为上一版。回放视频在 knee/native_grid5 和 knee/native_focus 中。真人视频使用 4 秒步幅，尾窗对齐结尾，按正弦平方权重重叠合并。
