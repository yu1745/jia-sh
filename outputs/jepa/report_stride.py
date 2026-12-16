from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
A=Path(__file__).resolve().parent/'stride'
sel=json.loads((A/'selection.json').read_text());result=json.loads((A/'results.json').read_text())
d=result['metrics'];changes=result['changes'];best=sel['best']
def label(name):
 if name=='resnet':return 'ResNet'
 if name=='previous':return '上轮 V-JEPA'
 mode=name[3:];return f'{int(name[1])*.6:.1f} 秒 · '+dict(mean='平均池化',space='空间',space_time='空间与时间差分',mean_z='平均池化 + 深度',space_z='空间 + 深度',time_z='时空差分 + 深度')[mode]
names=['resnet','previous',*sel['quality']]
rows=['# 时间跨度、空间细节和深度分支实验','',f"按监控集预选的方案为 **{label(best)}**，权重见 [{best}.pt]({best}.pt)。每个方案从相同的上轮高分辨率权重开始，冻结 ViT-B 和首个特征投影，训练其余时序适配器和六轴解码器。原 V-JEPA 是上轮完整模型。单独比较新实验时以 0.6 秒平均池化组为对照，它也接受了额外训练。",'',
'1,764 段训练，42 段监控，65 个留出动作各三个渲染版本，共 195 段测试。每组 1,000 步，批量 4，取相同顺序。每 100 步在监控集按旋转角误差 + 50 × 归一化误差 + 0.02 × 深度毫米误差选择 EMA 权重，允许第 0 步入选。先在三种跨度之间选择，再对选定跨度增加空间、差分和深度分支。最佳方案在查看测试结果前选定。数据已被多轮复用，区间未考虑模型筛选和重复试验。',
'',
'原生渲染 216×384，左右补边到 224×384，30 fps。各组输入保留 240 帧，按两帧一个时空块分成 120 个位置。按步幅 1、3、6 分组，每次 10 个位置，覆盖首尾中心间隔为 0.6、1.8、3.6 秒，ViT 后还原原顺序。下游时序网络仍能访问整段 8 秒。三种跨度都在同一个已有的 0.6 秒微调骨干上提取，结论仅适用于此次冻结设置。','',
'空间分支在原本 2×2 均值外保留四个位置的投影差异，经可学习的线性层加入原特征。时空分支额外提供前后两组时空块投影的有符号差。独立深度分支直接从网格读取 128 维特征、相对首帧变化及局部差分，通过两层 Transformer 输出相对深度残差。该分支绕开 32 维动作 Token，仍由相同六轴损失训练。未引入外部深度模型。','',
'## 测试结果','','旋转为平均三维夹角，位移为相对首帧的逐轴平均绝对误差。归一化按窗口内各轴绝对峰值计算，分母下限 1 厘米。无真人真值。','',
'|方案|步数|旋转 °|超过 90° 的帧 %|左右 mm|上下 mm|深度 mm|归一化误差|归一化深度|小幅深度 mm|大幅深度 mm|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for name in names:
 v=d[name]['video'];step='—'
 if name in sel['quality']:
  log=json.loads((A/(name+'.json')).read_text());step=min(log,key=lambda x:x['dev']['rotation_deg']+50*x['dev']['norm_mae']+.02*x['dev']['depth_mm'])['step']
 rows.append('|'+label(name)+'|'+str(step)+'|'+'|'.join(f'{v[k]:.4f}' for k in ['rotation_deg','over90_pct','x_mm','y_mm','depth_mm','norm_mae','depth_norm'])+f"|{d[name]['small']['depth_mm']:.2f}|{d[name]['large']['depth_mm']:.2f}|")
rows+=['','小幅和大幅按真实前后位置极差是否小于 0.30 米分组，分别有 24 和 41 支舞。只用于事后诊断。','',
'## 配对误差差值与 95% 区间','','按动作配对重采样 10,000 次，负数表示改善。','',
'|比较|旋转 °|深度 mm|归一化误差|','|---|---:|---:|---:|']
for key,entry in changes.items():
 a,b=key.split('-')
 if a==b:continue
 cells=[label(a)+' 减 '+label(b)]
 for k in ['rotation_deg','depth_mm','norm_mae']:
  r=entry[k];lo,hi=r['ci95'];n=4 if k=='norm_mae' else 2
  cells.append(f"{r['delta']:+.{n}f} [{lo:+.{n}f}, {hi:+.{n}f}]")
 rows.append('|'+ '|'.join(cells)+'|')
rows+=['','[逐舞数据](details.csv) · [全部指标与区间](results.json) · [验证集选型](selection.json)','',
'复现时依次运行 cache_stride.py、train_stride.py、eval_stride.py、report_stride.py。推理使用 infer_stride.models() 和 infer_stride.infer_rgb()，需要现有项目与上轮权重。']
(A/'README.md').write_text('\n'.join(rows),encoding='utf8')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','axes.titlecolor':'#142845','text.color':'#142845','font.size':10})
fig,axs=plt.subplots(1,3,figsize=(14,6.1))
fig.subplots_adjust(top=.8,left=.21,right=.98,bottom=.15,wspace=.12)
fig.text(.032,.917,'V-JEPA 2.1  /  时间跨度、空间细节与独立深度分支',fontsize=18,weight='bold')
fig.text(.032,.855,'同一批 65 支留出舞蹈，195 段渲染视频。各项越低越好，绿色为监控集选出的方案。',fontsize=11,color='#516274')
for j,(key,title) in enumerate(zip(['rotation_deg','depth_mm','norm_mae'],['旋转角误差（°）','深度误差（毫米）','归一化三轴误差'])):
 ax=axs[j];a=[d[k]['video'][key] for k in names]
 b=ax.barh(np.arange(len(names)),a,color=['#008573' if k==best else '#8798b0' if k in ['resnet','previous'] else '#3764ac' for k in names],height=.62)
 ax.bar_label(b,fmt='%.4f' if j==2 else '%.2f',padding=3,fontsize=9)
 ax.set_yticks(range(len(names)),[label(k) if not j else '' for k in names]);ax.invert_yaxis()
 ax.set_xlim(0,max(a)*1.24);ax.set_title(title,pad=10);ax.set_axisbelow(True);ax.grid(axis='x',color='#e5ebf1');ax.tick_params(length=0,pad=6)
fig.text(.032,.039,'秒数表示 V-JEPA 每次注意力计算覆盖的时间跨度。所有配置都保留 8 秒、240 帧输入。',color='#516274')
fig.savefig(A/'comparison.png',dpi=138)
if (A/'extra.json').exists():
 ext=json.loads((A/'extra.json').read_text())
 lines=['','','## 探索性追加实验','','查看七组测试结果后用 check_z.py 追加 0.6 秒和 1.8 秒两组，不参与首轮选型。差值为加入深度分支后减去原平均池化结果，负数表示改善。','','|跨度|旋转 °|原深度 mm|新深度 mm|深度差值及 95% 区间 mm|归一化误差|','|---|---:|---:|---:|---:|---:|']
 for k in (1,3,6):
  tag=f'k{k}_mean';old=d[tag]['video']
  if k==6:
   z=d[tag+'_z']['video'];c=changes[tag+'_z-'+tag]['depth_mm'];a,b=c['ci95']
  else:
   x=ext[str(k)];z=x['metrics'];a,b=x['ci95']['depth_mm']
  lines.append(f"|{.6*k:.1f} 秒|{z['rotation_deg']:.2f}|{old['depth_mm']:.2f}|{z['depth_mm']:.2f}|{z['depth_mm']-old['depth_mm']:+.2f} [{a:+.2f}, {b:+.2f}]|{z['norm_mae']:.4f}|")
 lines+=['','独立深度分支仅在 3.6 秒平均池化组显示明确改善，不能推断收益适用于所有跨度。','','[追加实验数据](extra.json) · [七组对照图](comparison.png)']
 with (A/'README.md').open('a',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
