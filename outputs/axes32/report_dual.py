from pathlib import Path
import json
H=Path(__file__).resolve().parent
items=[('原学习率','dual'),('新层加速','dual_fast')]
lines=['# 双通道中间表示对照','','使用上轮相同的预训练视觉编码器和混合解码器初始化。1,764 段训练，42 段监控，65 个独立测试动作各 3 个渲染版本，均为 8 秒。单通道对照复用上轮 1,800 步训练的最佳权重，重新前向计算验证一致。每组均按验证集旋转角误差加 50 倍归一化误差和 0.02 倍深度误差选取权重。','','32 维单位向量接受动作教师和六轴监督。新增 64 维取自空间投影和时序 Transformer 输出的拼接，经层归一化、线性层和层归一化。两路独立投影到 288 维后相加，新增投影初始化为零。第一轮自由特征层和融合投影的峰值学习率分别为 0.00011 和 0.000024。第二轮仅将这两处改为 0.001。第二轮在观察第一轮结果后追加，属于探索性实验。','','旋转为 SO(3) 角误差。位移为以窗口首帧为原点的逐轴平均绝对误差。归一化采用各轴窗口内最大绝对幅度，分母下限 1 厘米。置零与跨舞替换只在推理时干预后 64 维，保留前 32 维。偏差区间按 65 个动作配对重采样 10,000 次，不包含训练随机性。']
for name,folder in items:
 d=H/folder
 r=json.loads((d/'metrics.json').read_text())
 lines.extend(['',f"## {name}，验证选中第 {r['step']} 步",'','|配置|旋转 °|超过 90° 占比 %|左右 mm|上下 mm|深度 mm|归一化 MAE|动作余弦|','|---|---:|---:|---:|---:|---:|---:|---:|'])
 for k,n in [('single','单通道'),('dual','双通道'),('muted','置零'),('shuffled','跨舞替换')]:
  a=r[k]['video']
  lines.append(f"|{n}|{a['rotation_deg']:.3f}|{a['over90_pct']:.3f}|{a['x_mm']:.2f}|{a['y_mm']:.2f}|{a['depth_mm']:.2f}|{a['norm_mae']:.5f}|{a['cosine']:.5f}|")
 lines.extend(['',f"新增投影与原投影输出的均方根比值在三组外观上平均为 {sum(r['rms_ratio'].values())/3:.2%}，这是幅度比，不能解释为对结果的贡献比例。",''])
 for key,n in [('single','单通道'),('muted','置零'),('shuffled','跨舞替换')]:
  z=r['dual_minus_'+key]['depth_mm'];a,b=z['ci95']
  lines.append(f"- 双通道减{n}的深度误差差值为 {z['delta']:+.2f} mm，95% 区间 [{a:+.2f}, {b:+.2f}] mm。")
 lines.extend(['',f'[测试明细]({folder}/metrics.csv) · [按动作拆分]({folder}/by_dance.csv) · [训练记录]({folder}/training.json) · [权重]({folder}/best.pt)','',f'![{name}]({folder}/comparison.png)'])
lines+=['','## 复现','','在已有项目的 torch_cuda 环境中依次运行 dual.py、eval_dual.py、plot_dual.py。第二组向三条命令各添加 --fast-free。使用 infer_dual.py 验证 240 帧输入的推理路径。训练与评估需要现有项目数据缓存。']
(H/'dual_report.md').write_text('\n'.join(lines),encoding='utf8')
