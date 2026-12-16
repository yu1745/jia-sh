"""Run existing reference model on contiguous tracked intervals. Gaps never receive six-axis labels."""
from multiview import infer,load,W,HERE
from hybrid import combine,models
from rtm_eval import six
from visual_depth import infer as estimate_depth
from temporal_ref import correct
import numpy as np,sys,torch
sys.path.insert(0,str(HERE.parent))
from vmd6 import displacement
def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
def run():
    torch.set_num_threads(3)
    cache=np.load(W/'leginputs.npz')
    scores=cache['scores'];z=cache['z'];c=cache['crops'];v=cache['v'];dark=cache['dark']
    seen=(scores>0)&(dark<.65)
    usable=seen.copy()
    for i,j in runs(~seen):
        if i and j<len(seen) and j-i<=5 and dark[i:j].max()<.65:usable[i:j]=True
    net=load('fusion');nets=models()
    n=len(z);dof=np.full((n,6),np.nan);norm=np.full((n,6),np.nan);seg=np.zeros(n,int)
    anchor=np.zeros(n,int);quality=np.zeros(n)
    count=0
    for i,j in runs(usable):
        if j-i<17:continue
        count+=1
        a=slice(i,j);idx=np.maximum.accumulate(np.where(seen[a],np.arange(i,j),i))
        p=z[idx];b=(c[idx]-[426,240,0])/480+[.5,.5,0]
        _,R=infer(net,p,b,v[idx])
        xyz,_=combine(nets,p,b)
        depth=estimate_depth(p,b,v[idx])
        f,q,sel=correct(p,b,-depth,scores[a])
        xyz[:,2]=-f
        dof[a]=six(xyz,R)
        norm[a]=dof[a]
        norm[a,:3]=displacement(dof[a,:3])['position_return']
        quality[a]=q;anchor[i+sel]=1;seg[a]=count
        print(i,j,'anchors',len(sel),'range',np.round(np.ptp(dof[a,:3],axis=0),2),flush=True)
    valid=seen&(seg>0)
    pts=z[:,:,:2]*c[:,None,2:]/224+c[:,None,:2]-c[:,None,2:]/2
    conf=np.stack([z[:,k:k+2,2].mean(1) for k in (5,11,13,15)],1)
    conf[~valid]=np.nan
    np.savez(W/'legresults.npz',seg=seg,valid=valid,dof=dof,norm=norm,conf=conf,q=quality,anchor=anchor,pts=pts)
    ar=np.arange(n)
    for name,y in [('legs',dof),('legs_return',norm)]:
        data=np.c_[ar,ar/30,seg,valid,y,scores,conf,quality,anchor]
        data[~valid,4:10]=np.nan
        np.savetxt(HERE.parent/(name+'.csv'),data,header='frame,time_s,segment,valid,x,y,z,roll_deg,pitch_deg,yaw_deg,person_score,shoulder,hip,knee,ankle,quality,anchor',delimiter=',',comments='',fmt='%.7f')
    print('valid',valid.sum(),'mean',np.nanmean(conf,0),'anchors',anchor.sum(),'below',np.mean(pts[valid,15:,1]>=480))
    print('gaps',runs(~valid)[:30])
if __name__=='__main__':run()
