# 8 秒骨盆侧倾

在项目根目录运行，使用 torch_cuda 环境、原版 V-JEPA、已有 unified8 与 context8 权重，以及旧版真人复核数据。首次生成时先检查 artifacts/action_query/roll8/audit.jpg。缓存只在本机使用，改动配方后请使用新的缓存目录。

```powershell
python scripts/action_query/roll8_data.py --audit
python scripts/action_query/roll8_data.py
python scripts/action_query/roll8_baseline.py
python scripts/action_query/roll8_fit.py
python scripts/action_query/roll8_grid.py
python scripts/action_query/roll8_report.py
python scripts/action_query/roll8_context_check.py
python scripts/action_query/unified_real.py --grid
python scripts/action_query/native_review.py --roll8
python scripts/action_query/four_review.py --knee
node scripts/action_query/check_native.cjs
```

标签取 IK 后从右髋指向左髋的三维向量仰角。中立为零，舞者左髋高为正。绕竖直轴转动作为独立干扰保留，不再输出扭胯，不把偏航加到侧倾。画面黄线表示身体坐标下的角度，不是透视投影。灰字来自旧 mix 模型。

同一配方的正反侧倾成对划分。112 对训练、16 对验证、16 对测试，测试使用本轮训练外的 02、04 两个人体。按验证误差选权重，三个种子取平均。8 秒取 60 帧，ViT 输出 30 个时间位置。网格分支保留 12×7 格，利用两个全注意力层和每个时间位置的八个输出恢复 240 个角度。下蹲和摆臂由重训的单查询模型提供，与网格分支共享冻结视觉特征。偏航、俯仰仍取 V4。

metrics.json 按帧汇总，方向只统计真实绝对角度至少 5° 的帧。gain 为过原点拟合的预测对真值斜率。旧版以每 10 帧滑动一个 20 帧窗口，中心值线性插值。context.json 只在推理时分段限制网格分支时序均值和注意力，编码器仍看完整 8 秒，不能代替各窗口独立训练的对照。真人视频没有逐帧真值。
