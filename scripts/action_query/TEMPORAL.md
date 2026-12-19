# 多帧损失小样本实验

在仓库根目录用 torch_cuda 环境依次运行以下脚本。

```powershell
python scripts/action_query/temporal_data.py
python scripts/action_query/temporal_tail.py
python scripts/action_query/temporal_fit.py
python scripts/action_query/temporal_report.py
python scripts/action_query/temporal_real.py
```

需要原始 V-JEPA B、natural 组三个检查点及其合成缓存、原渲染资产和 v2 复核视频。实验输出在 artifacts/action_query/temporal，缓存位于 cache/action_query/temporal。训练缓存为第 12 个 Transformer 块的输入，未缓存可训练层的输出。推理不需要光流、骨骼或额外的运动模型。

第一步用三个种子集成，在 8 个留出块各两个视图上检查静帧、乱序、倒放和降采样。后续只用 natural 的 11 号种子初始化，固定 120 步。块 0–23 训练，48–55 测试，每块 12 窗口，固定选一个视图。测试中各 24 个扭胯正负对照，阈值 0.35，包含站立和走步。降采样指 20 帧中均匀选 10 帧各重复两次。乱序没有有效的真实舞蹈标签，只报告响应。真人 CSV 以窗口中心计时，输出为原始幅度，不经过网页两周期过滤或下蹲专用头。

- original 保持原权重。
- base 在原片、重复静帧、降采样窗口上训练幅度和成对差值。静止时保留下蹲与弯腰标签。
- loss 再监督相邻时间步的胯肩相对角度、下蹲和弯腰变化，分类乱序，约束降采样一致性，惩罚乱序新增的扭胯激活。
- delta 加入同一位置相邻特征的有符号差值和绝对差值。
- match 在 delta 上加入局部 3×3 跨帧余弦相似度分布，属于可微匹配，不输出光流场。

四组微调的 V-JEPA 最后一层学习率为 3e-6，其余可训练参数为 7e-5。前 11 层冻结。未替换已有网页权重。比较时使用 metrics.csv 的 normal 和 sparse 行。不同视图、静帧等均来自同一批动作，不能作为额外独立样本。
