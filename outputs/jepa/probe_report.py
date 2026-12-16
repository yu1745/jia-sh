from probe_plot import *
layer_names=dict(native='原始网格',grid='原始网格＋差分卷积',map='融合网格',pre='时序前 256',hidden='时序后 256',ln='层归一化 256',linear='固定投影 32',token='原动作 Token 32',pca32='PCA 32',adapt='微调原投影 32',fresh='新投影 32',null='零空间 224',deployed='原六轴模型')
layer_names.update(axial='24 格注意力＋加权汇总',ordered='24 格注意力＋按位置展开')
label=dict(resnet='ResNet',k6_space='V-JEPA')
titles=dict(yaw='偏航 ° ↓',over90='偏航超 90° % ↓',back_miss='背面判前 % ↓',depth_mm='深度 mm ↓',step_mm='半秒位移 mm ↓',amplitude_mm='半秒幅度 mm ↓',range_mm='全段幅度 mm ↓',moving_amp_mm='明显移动幅度 mm ↓',dir_pct='方向 % ↑',hit_pct='达标同向 % ↑',rev_pct='达标反向 % ↓',fp_pct='静止误报 % ↓',recall='召回 % ↑',precision='精确 % ↑',f1='F1 % ↑',delay_ms='完成偏差 ms ↓',circle_pct='近整圈召回 % ↑')
def report():
 by={(r['model'],r['layer']):r for r in read('summary')}
 ci=json.loads((L/'differences.json').read_text())
 main=['native','grid','map','pre','hidden','token']
 def table(ks,fs):
  lines=['|模型|取特征的位置或方法|'+'|'.join(titles[k] for k in fs)+'|','|---|---|'+'---:|'*len(fs)]
  for n in names:
   for layer in ks:
    if (n,layer) not in by:continue
    r=by[n,layer]
    lines.append('|'+label[n]+'|'+layer_names[layer]+'|'+'|'.join(f'{float(r[k]):.2f}' for k in fs)+'|')
  return '\n'.join(lines)
 rows=['''# 视觉特征中的偏航和前后移动信息

**结论**　现有 256 → 32 维线性投影削弱了两条路线中可读出的朝向信息。保持 32 维并重新学习投影，就能恢复大部分偏航表现。深度的变化依赖编码器和动作幅度。此次评估关注偏航与前后移动，尚未验证完整六轴、长视频和真人准确率。默认模型未改动。

**按任务选择读出位置**　建议后续以 V-JEPA 为主，偏航取原始网格加差分卷积，深度取融合网格直接展平。这两个位置分别测得 8.49° 偏航误差与 128.18 mm 深度误差，属于不同预测头。前者相对后者的偏航差 95% 区间为 [−4.64, −2.18]°，转身 F1 差区间为 [+1.45, +19.64] 个百分点。排除首秒后两者偏航误差为 8.47° 和 11.49°。两组 24 格注意力均未超过直接展平的偏航与深度均值。

V-JEPA 的原始网格配小投影时，三次偏航误差为 9.00°、9.22°、8.90°，对两套新外观平均为 8.97°。但三次明显前后移动命中率为 18.75%、0%、0%。融合网格直接展平后，深度误差从 215.98 降至 128.18 mm，明显前后移动命中率为 59.87%。小幅动作的深度表现仍不理想。可用同一编码器从不同层分别读出朝向和位移，需再以整套六轴验证。

![各层对照](stages.png)

## 1　固定编码器，改变取特征的位置

每个位置独立训练相同结构的时序预测头，预测水平朝向向量和前后位移。各数字为三个随机种子的指标均值，没有做模型集成。原六轴模型的偏航使用相同评估代码重算，仅作为参照，其训练任务和训练预算与预测头不同。**偏航角误差不同于之前的三维旋转夹角。**

''',table(main+['deployed'],['yaw','over90','back_miss','depth_mm','amplitude_mm','dir_pct','f1']),'''
“原始网格”取自通道投影或融合之前，配合一个小型共享通道读取层。第二行额外使用相邻时刻差分和卷积，读取能力不同，作为敏感性检查。空间网格保留了很多信息，但需要学习如何利用位置和时间关系。原始网格某项表现差，不能单独据此判定视觉编码器丢失了对应信息。

### 排除初始化阶段

不训练额外的初始化模块。保留完整 8 秒输入，计分时忽略开头 1 秒或 2 秒，避免把启动表现与后续跟踪混为一谈。这是片段内离线评估，无法代表其他连续长视频上的稳定性。

|V-JEPA 读取方式|首秒偏航 °|第 1–8 秒偏航 °|第 2–8 秒偏航 °|第 1–8 秒偏航超 90° %|
|---|---:|---:|---:|---:|''']
 measures={(r['layer'],float(r['from_s'])):r for r in read('interior') if r['model']=='k6_space'}
 for k in ['native','grid','map','pre','hidden','token','fresh','axial','ordered']:
  if (k,0) not in measures:continue
  rows.append('|'+layer_names[k]+'|'+'|'.join(f"{float(measures[k,start]['yaw']):.2f}" for start in [0,1,2])+f"|{float(measures[k,1]['over90']):.2f}|")
 rows+=['''
[全部时段数据](interior.csv)

### 24 个空间 Token 的追加对照

![V-JEPA 读取方式对比](focus.png)

在相同融合特征上单独测试延迟展平。每个时刻保留 6×4 个位置，每格 48 维，投影为 64 维，加空间与时间位置编码，先在各时刻的 24 格之间做注意力，再沿每格的 60 个时刻做注意力。加权版本用四组权重汇总 24 格。按位置版本把每格投影到 18 维再按原位置展开。两者分别为 730,192 和 753,630 个可训练参数。直接展平基线为 752,524。其余时序预测头、训练窗口、种子及步数相同，计算量不同。三种方案都在冻结的 V-JEPA 融合网格之上运行。网格格子对应图像区域，不绑定身体部位。

''',table(['map','axial','ordered'],['yaw','back_miss','depth_mm','hit_pct','fp_pct','f1']),'''
与 ResNet 的融合网格对比，V-JEPA 的配对偏航差为 −1.79°，95% 区间 [−3.23, −0.36]°。深度差 −14.15 mm，区间 [−32.65, +3.54] mm。背面误判率差 +9.43 个百分点，区间 [−14.49, +30.51]。推荐 V-JEPA 作为后续主线，保留 ResNet 作对照。当前数据不足以断言深度或背向的跨模型差距在新动作上稳定存在。

### 压缩过程的分解

''',table(['hidden','ln','linear','token','pca32','adapt','fresh','null'],['yaw','depth_mm','dir_pct','hit_pct','fp_pct','f1']),'''
- 层归一化取旧任务最后一个 LayerNorm 的输出。固定投影取其后 256 → 32 仿射层的结果。原动作 Token 再做单位长度归一化。两者得分接近。
- 微调原投影与新投影均保留 32 维和单位长度归一化，分别从旧权重与随机权重开始，用这次的偏航、深度监督联合训练投影和预测头。相比固定投影多 8,224 个可训练参数，上游网络都冻结。PCA 只用训练集拟合，作为无监督对照。
- 零空间取 256 维向量在原投影矩阵零空间中的 224 维坐标，原线性层对这些方向的响应为零。该部分也能预测朝向。信息可能有冗余，不能把这个结果解释成丢失了固定比例的信息。

### 差值的 95% 配对区间

按 65 个动作重采样 10,000 次，每次保留同一动作的三种外观、同一组种子。正数表示前者数值更高。区间未涵盖新训练种子的波动，也没有校正多次比较或反复复用留出集。

|模型|前者减后者|偏航 °|深度 mm|转身 F1 百分点|
|---|---|---:|---:|---:|''']
 for n in names:
  for x,y in [('token','hidden'),('linear','ln'),('token','linear'),('adapt','token'),('fresh','token'),('fresh','hidden'),('token','pre'),('map','native'),('axial','map'),('ordered','map')]:
   k=n+'_'+x+'-'+y
   if k not in ci:continue
   cells=[]
   for field in ('yaw','depth_mm','f1'):
    d=ci[k][field];a,b=d['ci95']
    cells.append(f"{d['diff']:+.2f} [{a:+.2f}, {b:+.2f}]")
   rows.append('|'+label[n]+'|'+layer_names[x]+' − '+layer_names[y]+'|'+'|'.join(cells)+'|')
 rows+=['''
## 2　位移方向、幅度、静止误报

''',table(main+['fresh'],['step_mm','moving_amp_mm','range_mm','dir_pct','hit_pct','rev_pct','fp_pct']),'''
用原始相对位移和统一米制尺度，无逐段峰值归一化或回中。半秒位移比较带符号的变化，幅度比较其绝对值，全段幅度比较最大值与最小值之差。间隔 15 帧取连续 6 帧均值计算位移。前后移动 ≥8 cm 记为明显移动，≤2 cm 记为近静止。方向只看正负，达标同向和达标反向还要求预测幅度 ≥8 cm。近静止误报指真实近静止而预测达标。672 个明显移动与 1,296 个近静止观测均含三种外观重复。

### 按真值深度极差和外观拆分

|模型|读取位置|小幅 24 支 mm|大幅 41 支 mm|只看 02、04 外观的偏航 °|只看 02、04 外观的深度 mm|
|---|---|---:|---:|---:|---:|''']
 bygroup={(r['model'],r['layer'],r['split']):r for r in read('splits')}
 for n in names:
  for layer in main+['fresh']:
   if (n,layer,'new') not in bygroup:continue
   cells=[format(float(bygroup[n,layer,group][key]),'.2f') for group,key in [('small','depth_mm'),('large','depth_mm'),('new','yaw'),('new','depth_mm')]]
   rows.append('|'+label[n]+'|'+layer_names[layer]+'|'+'|'.join(cells)+'|')
 rows+=['''
按真实轨迹深度极差 30 cm 分组，恒零预测在小幅组为 64.37 mm、大幅组为 331.76 mm。真值分组只用于分析，不作为推理条件。小幅动作的虚假漂移仍需处理。

## 3　转身识别

''',table(main+['fresh'],['recall','precision','f1','delay_ms','circle_pct']),'''
按[前次审阅规则](../audit/README.md)自动提取转身。展开偏航后按峰谷和停顿划分，净转角至少 120°，同向且中心相差不超过 0.5 秒时一对一匹配。按各自 90% 进度时刻计算匹配事件的完成偏差，召回率不同会影响可比较性。近整圈从 300° 起计。独立真值事件只有 33 次、近整圈 12 次，三种外观重复后分别为 99、36 次。事件指标的变化比逐帧偏航更不确定。

## 4　既有失败例的分项结果

同一支舞先平均三种外观，再平均三个训练种子。下表专门复查此前挑出的样例，不能代表总体表现。

|动作|模型|读取位置|偏航 °|偏航超过 90° 的帧 %|深度 mm|
|---|---|---|---:|---:|---:|''']
 for r in read('case'):
  if r['id'] in ['10366','10437'] and r['layer'] in ['native','grid','map','token','fresh','ordered','axial']:
   rows.append('|'+r['id']+'|'+label[r['model']]+'|'+layer_names[r['layer']]+'|'+'|'.join(f'{float(r[k]):.2f}' for k in ('yaw','over90','depth_mm'))+'|')
 rows+=['''
## 5　实验设置和边界

1. 用原来的 ResNet joint/e2e 和 V-JEPA 2.1 ViT-B/16 k6_space。1,764 个 8 秒训练窗口，42 个监控窗口，65 支留出动作 × 3 套外观。未用真人标签。三种外观是相同动作，不能当作 195 支独立舞蹈。两条路线沿用各自分辨率和渲染缓存，同一路线内部的对照更可靠。
2. 每段 240 帧对应 60 个时刻。ResNet 取融合前的多尺度 RGB 与运动特征，经 2×2 均值池化至 12×7×448；V-JEPA 取最后一层 768 通道输出，按当前适配器方式对两时刻、2×2 空间块求均值，得到 12×7×768。此处“原始”指尚未经过通道投影，已进行时空池化。融合网格分别为 48×6×3 和 48×6×4。其后读出投影层的 256 维特征、四层时序 Transformer 的 256 维输出以及最终 32 维 Token。
3. 输入用训练集通道均值和标准差标准化。向量输入通过固定正交扩展到 1,152 维并调整总体尺度，无可学习降维。原始网格先用每位置共享的 12 通道小投影，增加约 0.5 万或 0.9 万参数。差分对照改为 32 通道、拼接时间差分、3×3 空间卷积，额外增加约 4–5 万参数。所有位置共用相同结构但独立训练的 752,524 参数时序预测头，包括四层膨胀残差卷积、两层 Transformer 以及两个输出分支。输入维度不同，实际可利用自由度有差别。两组 24 格注意力对照另行替换输入层。
4. 每组使用 203、517、941 三个种子，批量 16，AdamW，峰值学习率 0.00042，预热及余弦衰减，固定 1,500 步的 EMA。损失为水平朝向向量平方误差、深度轨迹和相隔 1、15 帧的增量绝对误差。水平朝向投影小于 0.25 时排除角度误差。背面判前指真值前向轴的相机深度分量小于 −0.5，预测分量却大于 0。背向只有 1,638 帧，正向 37,476 帧，均值容易偏向正面。
5. [额外线性实验](linear.csv)仅用单个时刻的特征做岭回归，正则强度由监控集选取。它预测 4 帧平均朝向与以该时刻为中心、相隔 16 帧的深度变化。该口径用于比较线性可读性，与主实验的半秒事件指标分开。
6. 所有结果只衡量这些预测头能在留出视频中读到什么。没有估计信息熵，没有测量其他四轴或动作 Token 对其他任务的价值。新投影改变了潜在空间，不能直接接旧六轴解码器。

**复现**　使用项目 torch_cuda 环境。先运行上级目录 probe_native.py 和 probe_collect.py，再运行 probe_train.py，传入模型与位置参数（如 k6_space:map）。ResNet 和 k6_space 均运行 native、grid、map、pre、hidden、ln、linear、token、pca32、null、adapt、fresh，k6_space 额外运行 axial、ordered。之后运行 probe_linear.py、probe_eval.py、probe_interior.py、probe_splits.py、probe_verify.py --final、probe_replay.py、probe_plot.py、probe_report.py。依赖本机原始项目权重、缓存、视频和渲染环境。每次训练保存独立权重、监控曲线和逐帧预测，已存在的结果会复用。每种配置重载种子 203 的权重，以前四段测试视频回放核验。43 个新渲染样本的网格重新投影后与已有特征平均余弦相似度逐样本最低为 0.99999。

[汇总](summary.csv) · [逐种子](by_seed.csv) · [配对区间](differences.json) · [逐动作](case.csv) · [各外观与幅度](splits.csv) · [逐片原始计数](details.csv) · [一致性检查](checks.json) · [权重重载检查](reload.json)
''']
 (L/'README.md').write_text('\n'.join(rows)+'\n',encoding='utf8')
if __name__=='__main__':report()





