from competition import *
from bulk_train import metrics
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei']
a=np.load(where/'grad.npy')
res={}
titles=['其他监督合计','四个可疑动作','上下弹动','身体波浪','单侧提胯','重心转移','转身','下沉起身','扭胸','横移胯']
for sub,ix in [('all',a[:,2]>=0),('active',a[:,2]>0)]:
 d=a[ix,3:].reshape(-1,len(titles),2)
 m=d[:,:,0]
 vals=np.stack([m.mean(0),np.median(m,axis=0),(m<0).mean(0),(d[:,:,1]<-1).mean(0)],1)
 print(sub,len(d),vals.round(3))
 res[sub]=dict(zip(titles,vals.tolist()))
(where/'grad.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf8')
report('matched',np.load(where/'replay.npy'),targets()[0][test])
h=data['labels'][test,:,13]
ab={}
for tag in ['replay','remove','only','hip_up','no_chest','no_turn','no_both']:
 p=np.load(where/f'{tag}.npy')[:,:,13]
 r=metrics(p,h)
 r['amp']=float(abs(p[abs(h)>=.35]).mean())
 print(tag,r)
 ab[tag]=r
(where/'ablation.json').write_text(json.dumps(ab,indent=2))
fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
rows=list(csv.DictReader(open(where/'matched.csv')))
labels=titles[2:]
v=[next(r for r in rows if r['name']==key) for key in ['bounce','body_wave','hip_hike','weight_shift','turn','level','chest_twist','hip_side']]
x=np.array([[float(r[k]) for k in ['net','lo','hi']] for r in v])*100
ax=axs[0]
ax.errorbar(x[:,0],range(8),xerr=[x[:,0]-x[:,1],x[:,2]-x[:,0]],fmt='o',color='#107874',capsize=3)
ax.set(yticks=range(8),yticklabels=labels,title='漏检扭胯时其他动作的误报增量',xlabel='百分点（按舞蹈重采样的 95% 区间）')
ax.invert_yaxis();ax.axvline(0,color='#aeb5bc')
ax=axs[1]
bars=ax.barh(range(7),[r['ap']*100 for r in ab.values()],color=['#727b92','#cc8137','#196e73','#4275a2'])
ax.set(yticks=range(7),yticklabels=['原始 D 组','去掉四项监督','只练扭胯','扭胯权重 ×5','去掉扭胸','去掉转身','去掉扭胸和转身'],title='同样续训 96 步后的扭胯识别',xlabel='存在性 AP (%)')
ax.bar_label(bars,fmt='%.2f',padding=3);ax.set_xlim(0,max(b.get_width() for b in bars)*1.25)
ax.invert_yaxis()
fig.savefig(where/'ablation.png',dpi=140)
