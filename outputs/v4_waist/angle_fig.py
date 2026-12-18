from angle_probe import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
pred=np.load(D/'pred.npz')
def by(key,n):return pred[f'rms_{n}_{key}']
def mae(key,n):return np.nanmean(abs(by(key,n)-T))
ns=np.arange(1,13)
best=int(ns[np.argmin([mae('both',n) for n in ns])])
fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained')
ax=axs[0,0]
for k,title,color in [('body','换人体','#087f79'),('motion','换伴随动作','#536581'),('both','两者同时换','#ce6324'),('view','换人体和视角','#974273')]:
 ax.plot(ns,[mae(k,n) for n in ns],'.-',label=title,color=color)
ax.set(xticks=ns,title='逐层平均绝对误差（°）',xlabel='ViT 层号',ylim=(0,None));ax.legend(ncol=2,fontsize=9)
ax=axs[0,1]
for k,title,color in [('body','换人体','#087f79'),('both','同时换人体和伴随动作','#ce6324')]:
 for m,style,desc in [('ordered','-','相邻 5° 排序'),('exact','--','九档命中')]:
  ax.plot(ns,[metrics(by(k,n))[m]*100 for n in ns],style,marker='.',label=title+' · '+desc,color=color)
ax.set(xticks=ns,title='区分能力（%）',xlabel='ViT 层号',ylim=(0,103));ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,.84),ncol=2)
p=by('both',best)
ax=axs[1,0];ax.plot([0,40],[0,40],'--',color='#8c9699')
for j,(name,c) in enumerate(zip(['正面','侧面','背面'],['#087f79','#ce6324','#536581'])):
 a=p[V==j].reshape(-1,9)
 ax.plot(amps,a.mean(0),'.-',color=c,label=name)
 ax.fill_between(amps,*np.percentile(a,[10,90],axis=0),color=c,alpha=.09)
ax.set(title=f'第 {best} 层 · 换人体和伴随动作，阴影为 10% 至 90% 分位',xticks=amps,xlabel='设定单侧幅度（°）',ylabel='预测（°）');ax.legend()
ax=axs[1,1]
v=abs(p-T).reshape(8,3,-1).mean(2)
im=ax.imshow(v,aspect='auto',cmap='YlGnBu',vmin=0)
ax.set(xticks=[0,1,2],xticklabels=['正面','侧面','背面'],yticks=range(8),yticklabels=bodies,title=f'第 {best} 层 · 各人体绝对误差（°）')
for (i,j),val in np.ndenumerate(v):ax.text(j,i,f'{val:.2f}',ha='center',va='center',color='white' if val>v.max()*.55 else '#162934')
fig.suptitle('V-JEPA 2.1 ViT-B/16  |  0°–40° 受控扭胯  ·  逐通道时间波动 + 线性回归',fontsize=15)
fig.savefig(D/'layers.png',dpi=122);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True,layout='constrained')
for ax,key,title in zip(axes,['body','both'],['只换人体','同时换人体和伴随动作']):
 ax.plot(amps,amps,'--',color='#909797',label='理想值')
 for j,(label,col) in enumerate(zip(['手臂固定','摆臂','屈膝 + 摆臂'],['#087f79','#536581','#ce6324'])):
  mean=by(key,12)[U==j].reshape(-1,9).mean(0)
  ax.plot(amps,mean,'o-',label=label,color=col,ms=4)
  if key=='both':ax.annotate(f'{mean[0]:.1f}°',(0,mean[0]),xytext=(0,8),textcoords='offset points',color=col)
 ax.set(xticks=amps,title=title,xlabel='设定幅度（°）',ylim=(-10,55))
 ax.grid(axis='y',alpha=.14)
axes[0].set_ylabel('平均预测幅度（°）');axes[0].legend(frameon=False)
fig.suptitle('第 12 层 · 相同扭胯幅度在三种伴随动作下的读数',fontsize=14)
fig.savefig(D/'context.png',dpi=120);plt.close(fig)
rows=[]
for k in bodies:
 r=np.hstack([cv2.imread(str(C/f'{k}_0_{d}.jpg'))[:,:224] for d in [0,20,40]])
 cv2.putText(r,k,(9,30),0,.8,(0,0,180),2)
 rows.append(cv2.resize(r,(378,216),interpolation=cv2.INTER_AREA))
cv2.imwrite(str(D/'bodies.jpg'),np.vstack([np.hstack(rows[j:j+2]) for j in range(0,8,2)]))
print('best',best)
for n in ns:print(n,*[round(mae(k,n),2) for k in ['body','motion','both','tempo','view','interp']],round(metrics(by('both',n))['ordered'],3))
for k in ['body','both','tempo','view','interp']:print(k,np.round(list(metrics(by(k,best)).values()),3))
print('angle means',np.round(p.reshape(-1,9).mean(0),2),'ordered',np.round((np.diff(p.reshape(-1,9),axis=1)>0).mean(0),3))
print('view',v.mean(0),'pose',[abs(p[U==u]-T[U==u]).mean() for u in range(3)])
print('nonzero',abs(p[T>0]-T[T>0]).mean(),'body means',v.mean(1))
