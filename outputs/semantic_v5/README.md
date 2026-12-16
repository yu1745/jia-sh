# V5 全画面主模型与多机位对照

[后续随机方位角实验](azimuth_results.md) · [三角度同步抽查](azimuth_sample.jpg) · [随机视角与四机位真人对照](../motion_review/index.html?azimuth=1#first)

[主要结果](results.md) · [各动作和六轴](comparison.json) · [开发集选型](selection.json) · [机位对照区间](bootstrap.json) · [真人信号统计](real_summary.json) · [数据清洗](../v4_data_audit/README.md)

## 设计

所有组从同一份 V4 最佳 EMA 权重（原第 2125 步）重新建立优化器，继续更新全画面的空间投影、卷积、时序 Transformer、动作 Token 和预测头，共 1140840 个可训练参数。原 224 × 384 V-JEPA 2.1 主干继续冻结。32 动作和基础朝向共同接受监督，六轴仍参与反传。没有接入局部模型或人体定位器。每组训练 1500 步，batch 16，AdamW 峰值学习率 0.00018，种子 1303，使用同一开发集、同一评价函数选取快照。单次实验不能估计训练随机性的影响。

|目录|相对上一行的改动|
|---|---|
|long|在 V4 上继续原损失|
|balance|水平扭胯、扭胸、侧送胯、单侧提胯回归权重依次为 7、5、2.5、1.3，另按幅度增权|
|clean|不可靠帧按通道降权。六轴损失按该帧最低权重衰减，避免同一标签通过六轴再次引入|
|expand|每批 4 个位置抽取新增 299 个不同舞蹈 ID 的窗口|
|views|新增池中另加 80 个对应片段的 180° 机位|
|four|新增池中再加 152 个 ±90° 机位，共计 1727 训练窗口|

每 125 步在 42 个开发窗口评估一次。综合分为四个目标通道平均（方向 F1 + 0.4 × 相关系数 − 0.5 × 静止误报率），再加全通道平均 F1 的一半，减两倍动作 MAE、四倍解码误差。开发集与测试集的动作 ID 和训练集互斥。各组加权损失不同，不能直接比较其 loss 数值。加入机位后新增窗口抽样总额保持每批 4 个，原新增窗口的抽样频率也随之降低。

## 数据

只从原训练舞蹈的其他时间段搜索，禁止与原 8 秒窗重叠。先用骨架快速筛选，再用实际渲染人体的骨架重新计算标签并执行原 V4 质检。选出 320 个候选，按动作轨迹筛掉 21 个近重复。近重复筛查使用身体坐标差，先找相似子段，再要求至少 150 帧的对齐轨迹 RMS 距离低于 3.5 cm。该方法不能排除所有相似舞步。新增样本依然来自原渲染风格和帘幕类背景。

多机位使用固定相机。180° 和 ±90° 均同步重算相机相对朝向和水平位移，使用 V4 解码器校验。身体局部动作保持原符号。侧面必要时重新居中、调整视场，未通过可见性检查的 8 个机位剔除。普通测试集仍为 65 段 × 3 套外观。额外测试用 65 段的第一套外观各换一次 180° 机位，只用于评估。比较原生转身时，用真值偏航一秒内净变化绝对值 ≥ 35° 的帧对，计算预测变化与真值变化的环形绝对误差。反向机位包含人物转到各个朝向的片段。front 和 back 子集另取原先接近正面（±45°）的严格配对帧。按 65 个舞蹈 ID 聚类重采样 5000 次，区间反映样本波动。

真人视频仅对照激活，未用作训练和选型。real_summary.json 各数组按侧送胯、水平扭胯、扭胸、单侧提胯排序。峰值帧为 285、315、1470、1485、2180，来自原侧送胯复核表。韩舞 90、330、600、810 分别对应 3–10、11–16.5、20–24 和 27–32 秒。

## 本机复现

沿用 V4 原权重、标签、特征、VMD 动作、人体素材、本地渲染页面 work/spatial26b/hi.html 及本机的 Node、GPU 和 Conda 环境。缓存路径在 work/semantic_v5 下。每个 8 秒窗口特征约 7.38 MiB。更改配方后须对相应 extra_features.py 命令加 --refresh。compact.py 只移除已经与合并缓存逐值验证一致的分块。

```powershell
conda activate torch_cuda
python outputs/semantic_v5/mine.py
python outputs/semantic_v5/views.py
python outputs/semantic_v5/sides.py
python outputs/v4_data_audit/clean.py
python outputs/v4_data_audit/coverage.py
python outputs/v4_data_audit/extra.py
python outputs/semantic_v5/extra_features.py
python outputs/semantic_v5/extra_features.py --back
python outputs/semantic_v5/extra_features.py --sides
python outputs/semantic_v5/extra_features.py --paired
python outputs/semantic_v5/compact.py
foreach ($mode in @('long','balance','clean','expand','views','four')) {
    python outputs/semantic_v5/train_main.py $mode
}
python outputs/semantic_v5/evaluate.py
python outputs/semantic_v5/paired_stats.py
python outputs/semantic_v5/evaluate.py --real
python outputs/semantic_v5/evaluate.py --real --four
python outputs/motion_review/export.py
node outputs/motion_review/check.cjs
```

### 随机方位角扩展

在原四机位流程后依次执行。每增加一个训练角度，直接写入 60 × 84 × 768 个 FP16 数值，无需另存整段 RGB。192 个训练机位和 65 个斜角评估机位合计约 1.85 GiB。缓存用配方哈希校验，重启可接续上一次写入。检查缩略图只取每个分组前八个窗口的四帧。重复组和随机组的原 V4 权重、训练代码及开发集选型规则一致。两组保存路径独立。

```powershell
python outputs/semantic_v5/azimuth.py
python outputs/semantic_v5/azimuth_render.py
python outputs/semantic_v5/azimuth_check.py
python outputs/semantic_v5/train_main.py repeat
python outputs/semantic_v5/train_main.py random360
python outputs/semantic_v5/azimuth_eval.py
python outputs/semantic_v5/evaluate.py --real --random360
python outputs/semantic_v5/azimuth_report.py
python outputs/motion_review/export.py
node outputs/motion_review/check.cjs
```
