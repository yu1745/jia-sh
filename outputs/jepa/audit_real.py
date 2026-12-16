from audit_metrics import *
import sys
sys.path.insert(0,str(B.parents[1]))
from vmd6 import displacement
def fuse(windows,starts,offset,mixed=False):
 # Same temporal weights, SVD, velocity integration and smoothing as predict_joint.infer
 hop=12 if starts[1]==6 else 30
 sel=np.where((starts>=offset)&((starts-offset)%hop==0))[0]
 if mixed:sel=np.where((starts>=offset)&np.isin((starts-offset)%24,[0,6]))[0]
 if mixed==2 and offset==30:sel=np.r_[np.where(starts==30)[0],np.where((starts>=36)&np.isin(starts%24,[12,18]))[0]]
 sel=np.unique(np.r_[sel,len(starts)-1])
 n=starts[-1]+240-offset
 w=np.sin((np.arange(240)+.5)*np.pi/240)**2+.002
 rot=np.zeros((n,9));v=np.zeros((n,3));tot=np.zeros(n);cnt=np.zeros(n)
 for i in sel:
  k=starts[i]-offset;p=windows[i]
  rot[k:k+240]+=p[:,3:]*w[:,None];tot[k:k+240]+=w
  v[k+1:k+240]+=np.diff(p[:,:3],axis=0)*w[1:,None];cnt[k+1:k+240]+=w[1:]
 v[1:]/=cnt[1:,None]
 pos=smooth(v.cumsum(0),1.8,axis=0);pos-=pos[:1].copy()
 u,_,vt=np.linalg.svd(smooth(rot/tot[:,None],1.65,axis=0).reshape(-1,3,3))
 u[:,:,-1]*=np.linalg.det(u@vt)[:,None]
 return np.c_[pos,(u@vt).reshape(n,9),displacement(pos)['position_return']]
def report(a,b):
 err=rot(a[...,:12],b[...,:12])
 dz=a[...,2]-b[...,2]
 x=sign(delta(a));y=sign(delta(b))
 res=dict(rot=err.mean(),p95=np.percentile(err,95),over90=pct(err>90),depth_mm=abs(dz-dz[...,:1]).mean()*1000,step_depth_mm=abs(delta(a)[...,2]-delta(b)[...,2]).mean()*1000)
 for j,axisname in enumerate(['lat','up','depth']):
  u=x[...,j];v=y[...,j];active=(u!=0)|(v!=0)
  res[axisname+'_change']=pct(u!=v)
  res[axisname+'_active']=pct(active)
  res[axisname+'_flip']=pct((u*v<0)[active])
 return res
def scan():
 rows=[];details=[];evs=[]
 for file in sorted(f for f in B.glob('BV*.npz') if 'resnet' not in f.name and 'k6_space' not in f.name):
  a=np.load(file);s=a['starts'];pred=a['pred'];clip=file.stem
  assert np.isfinite(pred).all()
  for j,name in enumerate(names):
   win=pred[:,j];all0=fuse(win,s,0)
   for sec in [1,2,4]:
    f=sec*30
    left=np.where((s%30==0)&(s<=s[-1]-f))[0]
    right=left+f//s[1]
    u=win[left,f:];v=win[right,:-f]
    assert np.all(s[right]-s[left]==f)
    meta=dict(clip=clip,model=name,offset=sec)
    rows.append(dict(**meta,kind='raw',n=len(u),**report(u,v),display_mae=''))
    raw=rot(u,v)
    for k,i in enumerate(left):
     details.append(dict(**meta,start=s[i]/30,mean=raw[k].mean(),peak=raw[k].max(),peak_time=(s[i]+f+raw[k].argmax())/30,over90=pct(raw[k]>90)))
    b=fuse(win,s,f);base=all0[f:]
    assert b.shape==base.shape
    for kind,sl in [('fused',slice(None)),('interior',slice(240,-240))]:
     z,q=base[sl],b[sl]
     rows.append(dict(**meta,kind=kind,n=len(z),**report(z,q),display_mae=abs(z[:,12:]-q[:,12:]).mean()))
    for r,offset in [(b,sec)]+([(all0,0)] if sec==1 else []):
     evt=events(r)
     evs.append(dict(clip=clip,model=name,offset=offset,count=len(evt),events=json.dumps([[round(t/30+offset,2) for t in h[:3]]+[round(h[4])] for h in evt])))
     np.savez(B/(clip+'_'+name+'_'+str(offset)+'.npz'),t=np.arange(len(r))/30+offset,data=r)
 write('windows.csv',rows);write('window_pairs.csv',details);write('real_turns.csv',evs)
 for r in rows:
  if r['kind']=='interior' and r['offset']!=1:continue
  print(r['clip'][-9:],r['model'],r['offset'],r['kind'],*[round(float(r[k]),3) for k in ('rot','p95','over90','depth_mm','step_depth_mm','depth_change')],r['display_mae'])
if __name__=='__main__':scan()



