from audit_metrics import *
def read(k):return list(csv.DictReader((B/(k+'.csv')).open(encoding='utf-8-sig')))
labels=dict(resnet='ResNet',k6_space='V-JEPA')
def doc():
 lines=['''# 六轴诊断实验

沿用 ResNet joint/e2e 和验证集预选的 V-JEPA 2.1 ViT-B/16 k6_space，全程冻结。合成测试为 65 个未训练动作 × 原版、02、04 三种外观，每段 8 秒。原始预测重算的逐舞旋转均值与上轮最大偏差低于 0.00002°。真人只测一致性，不能从中计算准确率。

**结论**　优先排查起始朝向、半转漏检和深度幅度。保留两套基线。新指标仅用于离线评估，未修改展示的回中规则或训练目标。

## 1　失败案例

[播放 72 秒对照视频](failures.mp4) · [逐段误差](cases.csv) · [逐段事件](events.csv)

![开头背向误判](preview.png)

画面使用 V-JEPA 测试配置与对应种子重渲染，ResNet 预测来自同动作、同外观编号的低分辨率旧缓存。两套输入没有逐像素对齐。箭头朝下表示面向镜头。曲线保留连续角度，首帧只加减整圈以靠近真值。深度正值朝镜头，原始位移不回中。旋转超 90° 按完整三维姿态统计。下表均为选出的困难样例，不代表总体发生率。

|视频位置|动作、外观|观察|
|---|---|---|
|00:00–00:24|10366 原版、02、04|真值在约 4.4 秒转身。04 中两模型提前大幅旋转。V-JEPA 的严重错帧率从原版 8.75% 升至 55.42%。外观相关，无法据此把原因归于单一服装因素。|
|00:24|10437 原版|开头真值约 170°，V-JEPA 约 10°，漏掉第一次半转，之后的整圈能匹配。三种外观均有约 23%–24% 严重错帧，ResNet 均为零。|
|00:32|10448，02|开头参考方向约 72°，两模型均接近 −170°。ResNet 发生反向转身。|
|00:40|10503，04|真值没有达到 120° 的转身，ResNet 在约 6 秒报出约 197° 的转身。|
|00:48|10265，04|V-JEPA 尾段旋转偏离，严重旋转错帧 15.83%，偏航超 90° 仅 10.42%，还涉及其他旋转分量。|
|00:56|10196 原版|两模型大致跟上转向，但第 6 秒真值较起点远约 14 cm，V-JEPA 估计靠近约 87 cm。|
|01:04|10303，02|第 4 秒真值远离约 159 cm，V-JEPA 估计约 258 cm。深度并非一律偏小。|

## 2　重新评估位移和转身

保留原来逐段逐轴除以自身峰值的轨迹形状误差，另列米制误差、固定尺度误差和事件指标。固定尺度取 1.70 米作为共同参照，只改变单位，未测量真人身高。所有方向判断在归一化与回中之前进行。

在每个 8 秒片段内，从第 0 帧起每 15 帧取连续 6 帧均值，相邻均值相减，得到 15 个半秒位移。单轴真值绝对值 ≤2 cm 视为该轴近静止，≥8 cm 视为明显移动，中间区间不计。预测达 8 cm 且同向为命中，达标反向为反向，其余为未达阈值。近静止时预测达标为误报。时间窗重叠且外观重复，不作为独立样本。

|模型|方向|峰值归一化 MAE|固定尺度 MAE|误差 mm|静止误报|明显移动命中|反向|未达阈值|
|---|---|---:|---:|---:|---:|---:|---:|---:|''']
 for r in read('axes'):
  if r['threshold']!='0.08':continue
  axis={'lateral':'左右','vertical':'上下','depth':'前后'}[r['axis']]
  lines.append(f"|{labels[r['model']]}|{axis}|{float(r['peak_mae']):.4f}|{float(r['fixed_mae']):.4f}|{float(r['mm']):.1f}|{r['false_pct']}%|{r['correct_pct']}%|{r['reverse_pct']}%|{r['miss_pct']}%|")
 lines.append('''
前后轴有 672 个明显移动观测、1,296 个近静止观测，分别来自 224 和 432 个时间区间。明显移动时，预测位移与真值之比的中位数为 0.67 和 0.62。未达阈值时方向仍然正确的比例为 82% 和 75%。保持真值分组不变，将预测阈值降至 5 cm，命中升至 67.1% 和 66.2%，静止误报也升至 10.7% 和 6.8%。单纯放大输出有代价。

按真值整段深度极差分层，低于 30 cm 的 24 支舞中，恒零、ResNet、V-JEPA 的 MAE 为 64.4、92.6、85.5 mm。其余 41 支为 331.8、182.4、196.3 mm。分组只用于分析，推理时无法读取真值。按动作配对重采样 10,000 次，V-JEPA 相对 ResNet 静止误报差为 −1.62 个百分点，95% 区间 [−2.94, −0.23]，明显移动命中差为 −0.15 个百分点，区间 [−5.65, +5.38]。分析具有探索性，多轮复用测试集且未作多重比较校正。

[三轴及阈值敏感性](axes.csv) · [只改变预测阈值](depth_thresholds.csv) · [逐段深度](depth_clips.csv) · [配对区间](bootstrap.csv)

### 转身事件

取朝前轴的水平投影，长度小于 0.25 时用邻近有效角线性插值。偏航角展开后做 σ=2.5 帧高斯平滑。用突出度 ≥70° 的峰谷及持续 ≥0.6 秒低于 45°/秒的停顿中点分段。单段净转角 ≥120° 记一次转身。以进度首次过 50% 为中心时刻，90% 为完成时刻。同向且中心相差不超过 0.5 秒时一对一匹配。按每圈容许首圈缺 60° 统计近整圈数，即 floor((绝对转角+60°)/360°)。规则从连续输出提取评估事件，未切分训练动作。

有 25 支舞含转身，共 33 次真值事件，按三种外观重复观测 99 次。12 圈对应 36 次观测。其余 40 支舞也参与误报统计。

|指标|ResNet|V-JEPA|
|---|---:|---:|
|匹配 / 预测 / 真值|58 / 78 / 99|52 / 72 / 99|
|转身召回率|58.6%|52.5%|
|转身精确率|74.4%|72.2%|
|有转身片段的次数正确率|58.7%|50.7%|
|有转身片段的事件全部匹配率|45.3%|38.7%|
|近整圈匹配|27 / 36|32 / 36|
|已匹配事件完成时间平均绝对误差|161 ms|172 ms|
|已匹配事件平均有符号延迟|−80 ms|−64 ms|
|两者共同匹配的 43 个事件平均绝对误差|166 ms|128 ms|

负延迟表示提前。完成时间误差是相对于各自转角的 90%，未匹配事件未纳入。改用 90° 阈值两者召回均为 58.7%，150° 为 62.3% 和 63.8%。120° 召回差的配对区间跨零，现有样本不足以排出稳定优劣。上述指标衡量与 VMD 代理标签的一致程度，未经人类语义标注验证。

[阈值对照](turns.csv) · [完成时间差](matched_turns.csv) · [逐舞计数](counts.csv)
''')
 return lines
def chart():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','xtick.color':'#475569','ytick.color':'#475569','axes.titlecolor':'#142845','text.color':'#142845','font.size':10})
 fig,axs=plt.subplots(2,2,figsize=(12,7.5))
 fig.subplots_adjust(top=.8,left=.075,right=.965,bottom=.15,wspace=.18,hspace=.48)
 fig.text(.045,.92,'真人视频  /  改变窗口起点，预测会差多少？',fontsize=18,weight='bold')
 fig.text(.045,.862,'上排比较单窗的半秒前后位移差，下排比较整段融合后错开 1 秒的旋转差。数值越低越稳定。',fontsize=11,color='#516274')
 for i,title in enumerate(['03:30–05:00','07:35–09:00']):
  ax=axs[0,i];bx=axs[1,i]
  for j,(n,c) in enumerate(zip(names,['#bd6415','#166da5'])):
   r=[r for r in read('phase') if r['model']==n and ['0330','0735'][i] in r['clip']]
   ax.plot([int(x['frames'])/30 for x in r],[float(x['step_depth_mm']) for x in r],'.-',ms=7,lw=2,label=labels[n],color=c)
   ar=[float(x['rot']) for x in read('control') if x['model']==n and ['0330','0735'][i] in x['clip']]
   bars=bx.bar(np.arange(3)+(j-.5)*.33,ar,width=.31,color=c)
   bx.bar_label(bars,fmt='%.2f°',padding=3,fontsize=10)
  ax.set_title(title+'    /    位移差（mm）',loc='left',weight='bold');ax.set_ylim(0,34)
  ax.set_xlabel('起点相差（秒）');ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
  bx.set_title(title+'    /    旋转差（°）',loc='left',weight='bold')
  bx.set_xticks(range(3),['固定 12 帧','交替 6、18 帧','交替且错开采样点']);bx.set_ylim(0,6)
  for a in [ax,bx]:a.grid(axis='y',color='#e5ebf1');a.set_axisbelow(True);a.tick_params(length=0,pad=5)
 fig.text(.045,.045,'仅检验同一录像两个片段的重复性。交替步长平均仍为 12 帧。右侧对照除首尾边界外不共用起点。',color='#516274')
 fig.savefig(B/'stability.png',dpi=150)
 plt.close(fig)
if __name__=='__main__':chart()
def finish():
 lines=doc()
 lines.append('''
## 3　真人滑窗一致性

![滑窗一致性](stability.png)

两段全身视频来自同一条 BV1FyHX6zEUN，第三段 BV1rRhGekE4N 为黑裙、腿部遮挡压力测试。沿用原裁剪和补边，30 fps，统一从 224×384 RGB 解码，ResNet 使用 2×2 均值缩至 112×192。与旧版从源片直接缩小的输入可能有细微差异。未用真人数据训练。

- 单窗按整秒取锚点，比较两个 8 秒窗口重叠的 7、6、4 秒。旋转差按 SO(3) 夹角计算。深度在共同起点对齐，半秒位移差无需对齐。状态分为正、负、未达 8 cm，状态变化包括进入和离开静止区，不能等同于反向。
- 整段融合沿用正弦平方权重、旋转矩阵平均后正交化、位移差分加权后积分和平滑。比较原片与跳过前 1、2、4 秒推理后的相同时刻。回中差为两次输出各自应用 30 秒回中和逐轴归一化后的三轴 MAE。米制数值是两次预测差，真人绝对尺度未知。
- 两段全身视频每 6 帧预先计算一窗，标准融合每 12 帧取一窗。错开 2、4 秒恰好为步长整数倍，主体区间复用相同起点，仅边界和积分常数不同。遮挡片每 30 帧取一窗，三种偏移全部对齐，主要看单窗。每段都补齐最后一窗。

|片段|模型|错开秒|单窗旋转差 °|单窗半秒深度差 mm|融合旋转差 °|融合半秒深度差 mm|融合前后状态变化|回中差|
|---|---|---:|---:|---:|---:|---:|---:|---:|''')
 r=read('windows')
 for a,b in zip([x for x in r if x['kind']=='raw'],[x for x in r if x['kind']=='fused']):
  assert all(a[k]==b[k] for k in ['clip','model','offset'])
  title='03:30' if '0330' in a['clip'] else '07:35' if '0735' in a['clip'] else '遮挡'
  lines.append(f"|{title}|{labels[a['model']]}|{a['offset']}|{float(a['rot']):.2f}|{float(a['step_depth_mm']):.2f}|{float(b['rot']):.2f}|{float(b['step_depth_mm']):.2f}|{b['depth_change']}%|{float(b['display_mae']):.4f}|")
 lines.append('''
第二段已知的转身，两套模型在 0、1、2、4 秒起点都检出，中心落在片段第 55.33–55.40 秒。ResNet 标准融合的转身总数随起点变为 5、3、5、5，V-JEPA 均为 5。两者对其他时刻存在分歧，不能从数量一致推断时刻正确。第一段两套模型四个起点均检出 3 次。

### 追加对照　窗口起点与四帧分组

对相同锚点、相同时间区间扫描相差 6 至 126 帧的单窗。锚点每 2 秒取一个，比较第一窗第 126–239 帧与第二窗对应帧。ResNet 对起点是否为 4 的整数倍呈锯齿变化。第二段相差 24、30、36 帧时，半秒深度差为 10.46、26.29、11.35 mm。ResNet 每四帧拼成 12 个通道，这一现象与帧分组敏感相符，尚未隔离网络中的确切成因。

按相同平均开销比较固定步长 12 与交替步长 6、18。两次推理错开 30 帧，普通交替会复用部分起点，额外对照在第二次推理首窗 30 之后改取 36、42、60、66 等起点，除第二次首窗和共同末窗外不共用起点。三种方案的平均步长均约 12 帧。

|片段|模型|步长|旋转差 °|半秒深度差 mm|前后状态变化|共同区间转身数|
|---|---|---|---:|---:|---:|---:|''')
 for r in read('control'):
  title='03:30' if '0330' in r['clip'] else '07:35'
  s={'disjoint':'交替且错开','6+18':'6、18 交替','12':'固定 12'}[r['schedule']]
  lines.append(f"|{title}|{labels[r['model']]}|{s}|{float(r['rot']):.2f}|{float(r['step_depth_mm']):.2f}|{r['depth_change']}%|{r['turns0']} / {r['turns1']}|")
 lines.append('''
稳定也可能来自过度平滑。建议先在有真值的长合成序列上检验交替步长的半转召回、位移幅度和延迟，再决定是否改默认推理。

[窗口汇总](windows.csv) · [逐对窗口](window_pairs.csv) · [真人事件](real_turns.csv) · [步长扫描](phase.csv) · [融合对照](control.csv)

## 复现

在项目 torch_cuda 环境中依次运行上级目录的 audit_infer.py、audit_clips.py、audit_video.py、audit_metrics.py、audit_detail.py、audit_checks.py、audit_real.py、audit_phase.py、audit_report.py。依赖本机原始权重、缓存、B 站视频及渲染环境。audit_infer.py 会复用已存在的真人预测。audit_checks.py 包含静止、正反转、整圈、角度等价和方向分类自检。原始预测保存在本目录 synthetic.npz 及三个以原片命名的 npz 文件中。''')
 (B/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':finish()

