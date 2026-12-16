from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
D=Path(__file__).resolve().parent/'hi'
r=json.loads((D/'results.json').read_text())
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','axes.titlecolor':'#142845','text.color':'#142845','font.size':11})
fig,axs=plt.subplots(2,3,figsize=(14,7.5))
fig.subplots_adjust(top=.8,left=.062,right=.98,bottom=.14,hspace=.46,wspace=.25)
fig.text(.032,.92,'V-JEPA 2.1 ViT-B/16  /  四层微调与分辨率对照',fontsize=20,weight='bold')
fig.text(.032,.862,'65 支留出舞蹈，每支 3 个渲染版本。前两列使用 112×192 输入，后两列使用 224×384 输入。各项越低越好。',fontsize=12,color='#516274')
for ax,key,title in zip(axs.flat,['rotation_deg','over90_pct','norm_mae','x_mm','y_mm','depth_mm'],['平均旋转角误差（°）','旋转误差超过 90° 的帧（%）','归一化三轴平均绝对误差','左右位移（毫米）','上下位移（毫米）','深度位移（毫米）']):
 a=[r[t]['video'][key] for t in ['resnet','low','fixed','high']]
 bars=ax.bar(np.arange(4),a,color=['#3666b1','#8496ac','#c68a40','#008573'],width=.59)
 ax.bar_label(bars,fmt='%.4f' if key=='norm_mae' else '%.2f',padding=3,fontsize=10)
 ax.set_xticks(range(4),['ResNet','原 V-JEPA','仅换输入','四层微调'],fontsize=10)
 ax.set_ylim(0,1.24*max(a));ax.set_title(title,pad=10);ax.set_axisbelow(True);ax.grid(axis='y',color='#e5ebf1');ax.tick_params(length=0,pad=6)
fig.text(.032,.038,'“仅换输入”沿用低分辨率权重，改为高分辨率渲染与 20 帧分块。微调组同时更新最后四层、时序适配器和六轴解码器。',color='#516274')
fig.savefig(D/'comparison.png',dpi=138)
lines=['# 224×384 竖屏微调','',
'高分辨率输入由同一批 VMD 原生渲染到 216×384，左右各补 4 像素，30 fps，8 秒窗口。每个窗口均保留全部 240 帧。每 20 帧送入 ViT-B，2 帧组成一个时空块，每个时间位置有 24×14 个空间块。第 12 层后以时间和空间各 2 倍的平均池化对齐到 60×12×7，再送入原时序适配器。低分辨率实验的骨干每段使用 60 帧，分块长度也发生变化。',
'',
'沿用上一轮 V-JEPA 的适配器和解码器，训练 ViT 的第 9–12 层、输出归一化、时序适配器及六轴解码器。前八层和输入嵌入冻结。每段视频的 60 个动作向量接受教师监督与片内对比学习，六轴损失反向传播至解冻层。单段计算梯度，累积 4 段更新一次，1,764 段共 441 次更新。通过梯度检查点重新计算后四层以控制显存。没有镜像和调色增强。',
'',
f"42 个监控窗口按旋转角误差 + 50 × 归一化位移 MAE + 0.02 × 深度毫米误差选择微调权重，选中第 {r['step']} 步。测试 65 份动作各 3 个渲染版本。位移从每个窗口首帧计算，不做平滑或回中。旋转为 SO(3) 角误差。区间按 65 个动作配对重采样 10,000 次，没有计入训练种子变动。真人准确率尚未测量。",
'','![结果](comparison.png)','','|方案|旋转 °|超过 90° 帧 %|左右 mm|上下 mm|深度 mm|归一化误差|动作余弦|','|---|---:|---:|---:|---:|---:|---:|---:|']
for k,name in [('resnet','原 ResNet'),('resized','新渲染缩小后送入 ResNet'),('low','原 V-JEPA'),('fixed','V-JEPA 仅更换输入与分块'),('high','V-JEPA 高分辨率微调')]:
 a=r[k]['video']
 lines.append('|'+name+'|'+ '|'.join(f'{v:.4f}' for v in a.values())+'|')
lines+=['','原 ResNet 和原 V-JEPA 指标均从缓存预测重新计算，和原实验核对一致。resized 用相同高分辨率视频做 2×2 区域平均后送入原 ResNet，控制重渲染差异。fixed 和 high 使用完全相同的像素与分块，差异包含整个微调过程。没有单独对最后四层做因果归因。','','## 相对原 ResNet 的变化','','负数表示误差下降，余弦相似度相反。']
for k,a in r['vs_resnet'].items():
 l,h=a['ci95'];lines.append(f"- {k} 变化 {a['delta']:+.4f}，95% 区间 [{l:+.4f}, {h:+.4f}]。")
lines+=['','## 复现','','使用工作区 torch_cuda 环境，先运行 outputs/jepa/tune_high.py，再运行 test_high.py 与 report_high.py。推理使用 test_high.restore() 和 predict_rgb(models, frames)，需要上轮模型、原始骨干和本轮 hi/best.pt。输入 uint8 RGB 30 fps，尺寸为 384 高、216 或 224 宽。训练和测试脚本依赖原有渲染资源、教师与缓存。']
(D/'README.md').write_text('\n'.join(lines),encoding='utf8')
