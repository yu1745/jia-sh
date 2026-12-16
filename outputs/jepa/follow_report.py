from follow_check import *
def table(rows,fields):
 labels={'rot':'旋转 °','severe':'超90° %','first':'首秒 °','mm':'深度 mm','step_mm':'半秒深度 mm','dir':'移动命中 %','fp':'静止误报 %','recall':'转身召回 %','precision':'转身精确 %','time_ms':'完成偏差 ms','stability':'起点旋转差 °','stable_mm':'起点半秒差 mm'}
 tags={'old':'原模型','base':'原损失','depth':'深度','turn':'朝向','both':'联合'}
 out=['|模型|训练|步长|'+ '|'.join(labels[k] for k in fields)+'|','|---|---|---|'+'---:|'*len(fields)]
 for r in rows:
  name='ResNet' if r['model']=='resnet' else 'V-JEPA'
  s='单窗' if 'stride' not in r else ('交替' if r['stride'] else '固定')
  out.append('|'+name+'|'+tags[r['mode']]+'|'+s+'|'+'|'.join(f'{r[k]:.2f}' for k in fields)+'|')
 return '\n'.join(out)
a=read('short.csv');b=read('long.csv');c=read('shared.csv')
assert len(a)==10 and len(b)==len(c)==20
assert all(np.isfinite([v for k,v in x.items() if k not in ['mode','model']]).all() for x in a+b+c)
fields=['rot','mm','step_mm','dir','fp','recall','time_ms','stability','stable_mm']
doc=f'''# 六轴解码器监督与长视频滑窗实验

**判断**　交替滑窗改善了 ResNet 对起点变化的稳定性，平均旋转误差也略有降低。深度轨迹精度和完成时间没有同步改善。新增损失未表现出一致的整体收益。保留现有默认推理与权重，交替步长作为可选实验方案。

## 一　长视频对照

从原有 65 个留出动作中取足够长的 64 个，尽量以原片段为中心扩为 16 秒。统一固定相机、外观、光照和背景，按全段骨架范围调整取景。两段 240 帧渲染共享一个坐标原点，跨接缝的 240 帧标签已通过相对位置一致性检查。ResNet 全量跑 64 支，V-JEPA 从中按种子 77 固定随机抽取 8 支。两批均取原外观，不独立于此前留出集。

每支预计算 41 个 8 秒窗口。分别从第 0、30 帧起推理，比较固定 12 帧和交替 6、18 帧步长，均补末窗。两种策略每段从 0 开始均用 21 窗，从 30 开始均用 19 窗。以正弦平方权重融合旋转与位移差分，再积分、平滑。准确率按各自起点重设真值位移原点。重复性只在共同区间比较。两次起点作为重复观测，配对重采样单位为舞蹈。交替方案在两次起点之间会复用部分窗口，故同时检查对真值误差。

### 同一模型内比较，各自全部长序列

{table([r for r in b if r['mode']=='old'],fields)}

ResNet 旋转误差变化 −0.22°，按动作配对重采样 10,000 次的 95% 区间 [−0.45, −0.07]°。半秒深度误差变化 −0.59 mm，区间 [−0.74, −0.44] mm。累计深度误差变化 +0.59 mm，区间 [−1.05, +2.29] mm。两种步长共同匹配的 57 次转身观测，完成时间绝对偏差均值从 261 增至 286 ms，中位数均为 100 ms。该指标是事件完成时刻误差，不是运行时延。V-JEPA 样本很少，交替步长未显示同等收益。

### 同一批 8 支舞的横向比较

{table([r for r in c if r['mode']=='old'],fields)}

## 二　独立六轴解码器训练

冻结视觉编码器、适配器和 32 维动作 Token，分别从 ResNet joint/e2e 和 V-JEPA k6_space 当前解码器启动。各用 1,764 个训练窗口，42 个监控窗口，每组 600 步、批量 16、相同样本顺序和随机种子，AdamW 峰值学习率 0.000032，取第 600 步 EMA。原模型无额外训练，比较新损失时以相同步数的原损失组为基准。各组损失项不同，绝对 loss 不可跨组比较。

- 深度项比较 0.5 和 1 秒的位移，加入方向、幅度和近静止惩罚。
- 朝向项监督水平朝向及相隔 0.4 秒的相对转角，增加背面、首秒及快速转向的权重。
- 联合组同时启用两项。训练没有人工动作标注，也没有改动原始六轴定义。

短视频沿用 65 个动作、195 段渲染，用[前次评估规则](../audit/README.md)。每半秒前后净移动 ≥8 cm 且预测同向达标为命中，真值 ≤2 cm 而预测达标为静止误报。转身按 120° 事件规则匹配。下表均为合成数据。

{table(a,['rot','first','severe','mm','step_mm','dir','fp','recall','precision'])}

V-JEPA 深度组命中较原损失提高 1.64 个百分点，配对区间 [+0.75, +2.67]，同时半秒位移误差增加 0.39 mm，区间 [+0.15, +0.64]。ResNet 深度组静止误报增加 0.31 个百分点。朝向组各多匹配一次转身观测，召回差区间均跨零。结果不支持直接替换默认权重。重算原模型与上轮有轻微数值差异，来自特征缓存和解码批量。各组仅一个训练种子，区间不包含训练波动或多重比较修正。

### 新权重在长视频上的复核

{table([r for r in b if r['stride']==1 and r['mode']!='old'],fields[:7])}

[相同误报率的追加分析](matched_fp.csv)在测试集各自调整阈值到静止误报 5.02% 后，ResNet 原损失与深度组命中为 58.48% 和 57.59%，V-JEPA 为 62.80% 和 63.24%。该对照用于描述分数区分能力，阈值不能直接部署。下一步优先对原本背向与半转的失败样本检查动作 Token 中还保留多少朝向信息。本轮没有真人准确率真值。

[短序列明细](short_details.csv) · [短序列配对区间](short_ci.json) · [全部长序列](long.csv) · [长序列明细](long_details.csv) · [长序列步长差区间](long_ci.json) · [同批 8 支舞](shared.csv) · [共同事件延迟](common_delay.csv)

在 torch_cuda 环境依次运行上级目录 follow_cache.py、follow_long.py、follow_fit.py、follow_decode.py、follow_eval.py、follow_check.py、follow_fp.py、follow_report.py。需要原始 VMD、项目渲染资源、权重和特征缓存。已有解码器权重和渲染帧会复用，改变配置后需另设输出目录。每组训练曲线和权重见本目录同名 JSON 和 PT。
'''
(E/'README.md').write_text(doc,encoding='utf8')

