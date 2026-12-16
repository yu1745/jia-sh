from orient_plot import *
def write():
 m=j('selection');k=m['best'];ss=m['scores'][k];s=seeds[np.argmin(ss['individual'])]
 sums=read('summary');sample=read('seeds');views=read('views');rgb=j('rgb_check')
 assert rgb['kind']==k and rgb['seed']==s
 test=min(sums,key=lambda r:r['rot'])
 speed=j('speed')
 a=[f'''# V-JEPA 舞蹈视频三轴朝向对照

按预定的监控集规则选择 **{k} 组**，三次监控误差平均 {ss['mean']:.2f}°。单模型试用权重为 [{k}{s}.pt]({k}{s}.pt)，种子在该组内也按监控集选取。留出动作上平均三维误差最低的是 {test['model']} 组（{test['rot']:.2f}°）。下表按三个种子各自评分后求均值，未集成预测。

![朝向模型对照](compare.png)

## 结构建议

优先 A，保留 C 作为无卷积对照。A 三维旋转和转身 F1 的均值最好。C 的三维误差高 0.10°，95% 配对区间为 [−0.16, +0.34]°，现有样本不能稳定区分二者。C 的预测头更小，背向判前和超过 90° 的点估计更低。B 相对 A 的三维误差增加 0.55°，D 相对 C 增加 0.33°。在当前训练预算下，没有证据支持把 A 的时序卷积换成两层 Transformer，或给 C 加空间自注意力。

对[旧模型输出](previous.csv)复算相同指标，原 ResNet、原 V-JEPA 和 A 的三维误差为 17.06°、18.12°、10.91°，A 相对原 V-JEPA 降低约 40%。旧模型同时学习位移，使用不同的输入特征层和监督。此处比较的是整套朝向方案的差异，不能把改善全部归因于卷积。[与历史基准的区间](previous_ci.json)

## 数据与选型

固定上轮 V-JEPA 2.1 ViT-B/16 高分辨率权重，沿用 3.6 秒交错注意力。每段 8 秒、30 fps、224×384 RGB。视觉骨干先处理时空块，末层输出经池化得到 60×12×7×768 个数，尚未经过原来的 96 通道投影。四组都读取这份特征。训练 1,764 段，监控 42 段，留出 65 支舞、每支 3 套外观。依次训练 203、517、941 三个种子，每个种子的抽样顺序已核对一致。每次 1,500 步，批量 16，AdamW，峰值学习率 0.00042，预热 100 步、余弦衰减，固定取末步 EMA。

所有组只训练朝向。模型用两个三维基向量表示姿态，损失监督基向量、叉积得到的朝前轴和帧间变化，推理时正交化得到旋转矩阵。每个时刻预测 4 帧，共输出 240 个姿态。**不预测位移**。之前 8.49° 对应偏航与深度联合任务的偏航误差，不能与本轮三维旋转夹角直接比较。

主指标为第 1 秒至第 8 秒的 SO(3) 旋转夹角均值，忽略首 30 帧，仅在计分时排除。未训练额外启动机制。模型能访问完整窗口，未测在线延迟。选型写入 [selection.json](selection.json) 后再评估留出动作。该批动作已在项目中多次复用，适合对照，不能代表真人效果。

## 四种结构

共用每格 768 → 32 通道投影，拼接相邻时刻差分得到 64 维。所有结构末尾均有两层宽度 128 的时序 Transformer 和三轴输出层。

|组别|空间处理|进入公共时序层前的处理|
|---|---|---|
|A|3×3 步长 2 卷积，输出 6×4×48，按原位置展平|线性映射到 128 维，4 个残差时序卷积块，膨胀率 1、2、4、8|
|B|同 A|用 2 层时序 Transformer 替换时序卷积块，共 4 层|
|C|加空间位置编码，8 个可学习查询对 84 格做交叉注意力，输出 8×256|每个查询压至 128 维，分别沿时间做 1 层共享 Transformer，再按序拼接投影|
|D|在 C 的交叉注意力前加一层 84 格空间自注意力|同 C|

B 对 A 检验替换时序卷积的效果。D 对 C 检验新增空间自注意力的效果。A 对 C 同时改变空间读出和时间处理，结果适用于整套结构。C 和 D 的预测头没有卷积层，冻结视觉骨干仍沿用自身的时空块嵌入方式。

## 留出集表现

|组|监控 °|三维 °|整段三维 °|偏航 °|俯仰 °|横滚 °|三维超 90° %|背向判前 %|
|---|---:|---:|---:|---:|---:|---:|---:|---:|''']
 def row(r,fields):
  return '|'+r['model']+'|'+'|'.join(f'{r[f]:.2f}' for f in fields)+'|'
 for r in sums:a.append(row(r,['dev','rot','whole','yaw','pitch','roll','severe','back']))
 a+=['','三维误差为两个旋转之间的最小夹角。欧拉角沿用项目坐标约定，取最短环形差。偏航和横滚剔除真值朝前轴水平投影小于 0.25 的帧。背向判前指真值前向轴深度分量小于 −0.5 而预测大于零。除整段三维误差外，本表留出项均排除首秒。','','|组|转身精确 %|召回 %|F1 %|近整圈召回 %|完成时刻绝对偏差 ms|02、04 外观三维 °|','|---|---:|---:|---:|---:|---:|']
 for r in sums:
  v=next(x for x in views if x['model']==r['model'] and x['split']=='unseen')
  a.append(row(dict(r,new=v['rot']),['precision','recall','f1','circle_pct','delay_ms','new']))
 a+=['','沿用[转身事件定义](../audit/README.md)，完整 8 秒内净偏航至少 120°，同向且中心时刻相差不超过半秒时一对一匹配。按匹配事件的 90% 进度时刻比较完成偏差。33 次转身、12 次近整圈各以三套外观重复观测。','','### 训练重复性与开销','','|组|参数量|种子 203 °|种子 517 °|种子 941 °|单次训练 s|头部推理中位 ms|P90 ms|额外峰值显存 MiB|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in sums:
  n=r['model'];v=[t['rot'] for t in sample if t['model']==n]
  seconds=np.mean([j(n+str(t))['history'][-1]['seconds'] for t in seeds])
  a.append(f"|{n}|{r['params']:,.0f}|"+'|'.join(f'{b:.2f}' for b in [*v,seconds,r['median_ms'],r['p90_ms'],r['peak_extra_mb']])+'|')
 a+=['',f"设备为 {speed['gpu']}。训练时间含向 GPU 传输缓存特征和定期验证，不含渲染、视觉骨干、首次载入全库和保存权重。推理时间为一段 8 秒输入，特征和权重常驻 GPU，每组预热 12 次，交错运行 60 次并同步，含正交化。显存为预测头前向的额外分配。选中模型从 RGB 到旋转矩阵的 5 次实测平均 {rgb['seconds_per_clip']:.3f} 秒，不含视频解码或重叠窗口。",'','### 按舞蹈配对的差值和 95% 区间','','|组别差值|三维 °|偏航 °|转身 F1 百分点|背向判前百分点|','|---|---:|---:|---:|---:|']
 for key,entry in j('paired').items():
  values=[]
  for f in ['rot','yaw','f1','back']:
   d=entry[f];lo,hi=d['ci'];values.append(f"{d['diff']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
  a.append('|'+key+'|'+'|'.join(values)+'|')
 a+=['','前者减后者。重采样 65 个动作 10,000 次，保留同一动作的三种外观，在三个种子上求平均。区间未包含新训练种子的变异，也没有进行多重比较校正。','',f"## 复现及试用",'',f"运行上级目录 orient_train.py、orient_eval.py、orient_rgb.py、orient_previous.py、orient_plot.py、orient_report.py，使用项目 torch_cuda 环境与已有缓存。训练脚本会复用已保存的训练记录。选中模型的 RGB 入口为 [orient_rgb.py](../orient_rgb.py) 的 prepare_models() 和 infer_clip(models, frames)，需要项目原有视觉骨干。输入为连续 240 帧 uint8 RGB，输出 240×3×3 旋转矩阵。已对 4 段重新渲染的片段检查从 RGB 到旋转的完整路径，和缓存推理相比，最大单段平均角差 {max(v['mean_deg'] for v in rgb['checks']):.3f}°。默认六轴推理流程未修改。",'','[逐种子结果](seeds.csv) · [逐舞结果](cases.csv) · [逐片计数](details.csv) · [分外观](views.csv) · [配对区间](paired.json) · [耗时](speed.json) · [RGB 检查](rgb_check.json) · [示例三轴输出](sample_10196.csv)']
 (O/'README.md').write_text('\n'.join(a)+'\n',encoding='utf8')
if __name__=='__main__':write()

