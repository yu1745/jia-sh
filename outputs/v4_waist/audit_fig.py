from grid_report import *
from scipy.ndimage import gaussian_filter1d as gf
import sys
sys.path.insert(0,str(p.parent/'semantic_v4'))
from isolation import isolation,cfg
def peak(hz,ratio):
 j=np.zeros((600,17,3));w=np.deg2rad(25*np.sin(2*np.pi*hz*np.arange(600)/30))
 for k,phi in [(5,w*ratio),(11,w)]:
  j[:,k,0]=.2*np.cos(phi);j[:,k,2]=-.2*np.sin(phi)
 z=gf(np.clip(isolation(gf(j,1.05,axis=0,mode='nearest'),30)[0]/36,-1,1),30*cfg['smoothing_s'],mode='nearest')
 return max(abs(z[100:-100]))
freq=np.arange(.2,4.01,.025)
fig,ax=plt.subplots(1,3,figsize=(14,4.4),layout='constrained')
for rate,label,color in [(0,'肩固定','#005a61'),(.5,'肩同向转一半','#be5a35')]:
 a=[peak(x,rate) for x in freq]
 ax[0].plot(freq,a,label=label,c=color,lw=2)
ax[0].axhline(.35,c='#627080',ls='--',label='强帧阈值');ax[0].set(title='同样 ±25°，评分随节奏变化',xlabel='每秒完整往返次数',ylabel='评分器输出峰值',ylim=(0,.7));ax[0].legend(frameon=False,fontsize=9)
def duration(a):return np.diff(np.flatnonzero(np.diff(np.r_[False,a,False])).reshape(-1,2),axis=1).flatten()
runs=np.concatenate([duration(a) for a in g[:53]])
ax[1].hist(runs,bins=np.arange(0,runs.max()+2)-.5,color='#426183',rwidth=.9)
ax[1].axvline(12,c='#be5a35',ls='--',label='同组帧对起点间距 12 帧')
ax[1].set(title='独立测试动作中连续强帧的长度',xlabel='帧数（30 fps）',ylabel='连续片段数');ax[1].legend(frameon=False,fontsize=9)
v=np.mean([np.load(out/'space_original'/f'336_{s}.npy') for s in [11,23,37]],axis=0)
a=[]
for lo,hi in zip([0,.1,.2,.35,.5,.65],[.1,.2,.35,.5,.65,2]):
 mask=(h>=lo)&(h<hi)
 a.append([h[mask].mean(),v[mask].mean()])
a=np.array(a)
ax[2].plot([0,.8],[0,.8],ls='--',c='#b0b4ba',label='理想值')
ax[2].plot(a[:,0],a[:,1],'.-',lw=2,c='#005a61',ms=10,label='原权重第 12 层')
ax[2].set(title='模型高估弱动作、低估强动作',xlabel='标签均值',ylabel='模型预测均值',ylim=(0,.85));ax[2].legend(frameon=False,fontsize=9)
fig.savefig(out/'audit.png',dpi=134)
print(len(runs),np.median(runs),sum(runs<12),[peak(x,.5) for x in [.25,.5,1,1.5,2,2.5,3]])
