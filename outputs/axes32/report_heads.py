from pathlib import Path
import json
H=Path(__file__).resolve().parent
data=json.loads((H/'ablation.json').read_text())
names={'baseline':'6k 基线','long':'原规模 50k','large':'扩容 50k','visual':'视觉向量 50k'}
assert data.keys()==names.keys()
lines=['# 独立六轴解码器对照实验','',
'冻结视觉编码器与 VMD 动作编码器。各组从头训练，使用同一损失、批量 64 和余弦学习率计划。每 500 步按验证集平均旋转角误差加 25 倍归一化误差选取权重。50k 组重新安排了学习率衰减，和原 6k 组相比，步数和学习率轨迹均有变化。',
'',
'原规模为 4 层、宽度 192，扩容为 6 层、宽度 288。前两组在 946 支训练动作中取得 946,922 个相互重叠的窗口，随机加入高斯噪声，使用 70 支验证动作。视觉向量组从冻结的 pure/long.pt 读取渲染视频的预测向量，每支动作只取一个窗口，791 个训练、42 个验证。没有额外加噪。该组同时改变了训练分布和样本量，无法单独归因于输入类型。','',
'测试单位为 8 秒的 240 帧。旋转按 SO(3) 测地角取平均，位移为相对于窗口起点的逐轴平均绝对误差。归一化指标对预测和参考分别按本窗口各轴的最大绝对位移缩放，分母下限为 1 厘米，随后在三轴和帧上取平均。未使用真人展示视频中的平滑和 30 秒回中。CSV 的 x_mm、y_mm、depth_mm 依次表示左右、上下、前后，对应 ROS 的 Y、Z、X 轴。','']
for key,label in [('video','纯 RGB 视频，65 个留出动作各 3 种渲染'),('unseen','其中 2 种未见外观'),('gold','与视频逐帧对齐的 65 个窗口，输入视角变换后的 VMD 动作向量'),('vmd','标准 VMD 测试，65 支舞、1,043 个不重叠窗口')]:
 lines.extend(['## '+label,'','|组别|选中步数|旋转 °|超过 90° 的帧 %|左右 mm|上下 mm|深度 mm|归一化 MAE|','|---|---:|---:|---:|---:|---:|---:|---:|'])
 for name,r in data.items():
  m=r[key]
  lines.append(f"|{names[name]}|{r['step']}|{m['rotation_deg']:.2f}|{m['over90_pct']:.2f}|{m['x_mm']:.2f}|{m['y_mm']:.2f}|{m['depth_mm']:.2f}|{m['norm_mae']:.4f}|")
 lines.append('')
lines+=['## 视频误差差值及 95% 区间','','以舞蹈为单位，先平均 3 个渲染版本，再对 65 个动作进行 10,000 次配对自助重采样。负数表示误差降低。区间仅反映测试动作抽样变动，未覆盖训练随机种子差异。真人视频没有真值。','',
'|比较|旋转 °|左右 mm|上下 mm|深度 mm|归一化 MAE|','|---|---:|---:|---:|---:|---:|']
for name,base in [('long','baseline'),('large','baseline'),('large','long'),('visual','baseline'),('visual','long')]:
 cells=[names[name]+' 减 '+names[base]]
 for k in ['rotation_deg','x_mm','y_mm','depth_mm','norm_mae']:
  r=data[name]['video_delta_vs_'+base][k];a,b=r['ci95'];n=4 if k=='norm_mae' else 2
  cells.append(f"{r['delta']:.{n}f} [{a:.{n}f}, {b:.{n}f}]")
 lines.append('|'+ '|'.join(cells)+'|')
lines+=['','![测试对比](ablation.png)','','![训练曲线](curves.png)']
(H/'ablation.md').write_text('\n'.join(lines),encoding='utf-8')
