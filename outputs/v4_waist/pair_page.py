from restart_page import examples,C,D,H,ids,base64,json,np
from pair_report import load,seeds,P,out,features,offsets,factorial
def short(v):return v.round(4).astype(float).round(4).tolist()
info=json.loads((out/'report.json').read_text())
y=np.load(P/'data.npz')['y']
names={'previous':'上轮 B_open','unified':'统一骨骼标签','augment':'配对增强 · 无一致性','match':'配对增强 · 一致性 ×1','strong':'配对增强 · 一致性 ×4'}
if features:names.update(pre='时序前对齐',pre_var='时序前对齐 + 方差',late='时序后对齐',late_var='时序后对齐 + 方差')
if offsets:names.update(late='时序后对齐 · 基准',center='时间中心化',split='动静分离',calibrate='独立基线校准')
if factorial:names=dict(control='基准 · 时序后对齐',contrast='强弱差监督',means='跨人体均值监督',both='强弱差 + 跨人体均值',calibrate='上轮独立校准',unified='只统一标签')
models={s+(' · 开发集选中' if info['choice']==k else ''):np.mean([load(k,i)['test'] for i in seeds],axis=0) for k,s in names.items()}
direction=np.mean([np.load(D/f'B_phase/{i}.npz')['test'] for i in seeds],axis=0)
clips=[]
for i in examples():
 clips.append(dict(id=int(ids[i]),v=base64.b64encode((C/f'test{i}.mp4').read_bytes()).decode(),goal=short(y[i,:,0]),sign=short(y[i,:,1]),pred={k:short(v[i]) for k,v in models.items()},dir=short(direction[i])))
if offsets or factorial:
 for clip in clips:clip['compareLooks']=True
html=(H/'restart_view.html').read_text(encoding='utf-8-sig').replace('/*DATA*/null',json.dumps(clips,ensure_ascii=False))
html=html.replace('双输出模型','上轮独立方向模型').replace('扭胯 · 逐帧复核','扭胯 · 外观一致性').replace('标签由三维骨骼规则生成。','三种外观使用相同骨骼标签。')
(out/'review.html').write_text(html,encoding='utf8')
