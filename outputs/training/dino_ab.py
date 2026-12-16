"""Paired evaluation of the two historical checkpoints. Original files stay untouched."""
import csv, json, sys
import numpy as np
import torch
from multiview import infer,load,W,HERE,target
from visual_depth import infer as depth
from hybrid import models,combine
from temporal_ref import correct
from rtm_eval import six
from leg_infer import runs
from vmd6 import displacement

torch.set_num_threads(3)
O=HERE.parent
B=O/'dino_ab'
B.mkdir(exist_ok=True)
nets={k:load(k) for k in ('pose','fusion')}
sources={'real90':O/'BV1FyHX6zEUN_0330-0500.mp4','real85':O/'BV1FyHX6zEUN_0735-0900.mp4',
         'legs':O/'BV1rRhGekE4N.mp4','new':W/'dino_new30.mp4'}

def save(name,rows):
    with (B/name).open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def run(z,box,scores,v=None):
    # matched has a zero mask throughout training and evaluation. No RGB features needed.
    _,r=infer(nets['pose' if v is None else 'fusion'],z,box,v)
    feat=np.zeros((len(z),16,384),np.float32) if v is None else v
    d=depth(z,box,feat,mode='matched' if v is None else 'visual')
    x,q,sel=correct(z,box,-d,scores)
    return r,x,sel

def wrap(y):return (y+180)%360-180

def angle(a,b):
    return np.degrees(np.arccos(np.clip(((a*b).sum((1,2))-1)*.5,-1,1)))

def real(name):
    legacy=name in ['real90','real85']
    if legacy:
        a=dict(np.load(O/f'{name}.npz'))
        scores=a['scores'];z=a['points'];b=a['box']
        seg=np.ones(len(z),int);valid=np.ones(len(z),bool)
    else:
        a=dict(np.load(W/('leginputs.npz' if name=='legs' else 'dino_new.npz')))
        scores=a['scores'];z=a['z']
        w,h=(852,480) if name=='legs' else (1536,864)
        b=(a['crops']-[w/2,h/2,0])/h+[.5,.5,0]
        if name=='legs':
            old=dict(np.load(W/'legresults.npz'))
            seg,valid=old['seg'],old['valid']
        else:
            valid=scores>0;usable=valid.copy();seg=np.zeros(len(z),int)
            for i,j in runs(~valid):
                if i and j<len(z) and j-i<=5:usable[i:j]=True
            for n,(i,j) in enumerate(runs(usable),1):
                if j-i>=17:seg[i:j]=n
            valid &= seg>0
    out={m:np.full((len(z),6),np.nan) for m in ['pose','fusion','pose_norm','fusion_norm']}
    base=models()
    anchors=0
    for k in np.unique(seg[valid]):
        ii=np.flatnonzero(seg==k)
        idx=np.maximum.accumulate(np.where(valid[ii],ii,ii[0]))
        zz,bb=z[idx],b[idx]
        xyz=combine(base,zz,bb)[0] if not legacy else a['xyz'].copy()
        r,x,sel=run(zz,bb,scores[ii])
        anchors+=len(sel)
        xyz[:,2]=-x
        out['pose'][ii]=six(xyz,r)
        if legacy:
            # Use the exact original production output, not a resampled source.
            out['fusion'][ii]=six(a['xyz'],a['R'])
        else:
            r,x,sel2=run(zz,bb,scores[ii],a['v'][idx])
            assert np.array_equal(sel,sel2)
            xyz[:,2]=-x
            out['fusion'][ii]=six(xyz,r)
        for m in ['pose','fusion']:
            y=out[m][ii].copy()
            y[:,:3]=displacement(y[:,:3])['position_return']
            out[m+'_norm'][ii]=y
    if legacy:
        oldcsv=np.loadtxt(O/f'{name}.csv',delimiter=',',skiprows=1)
        assert np.max(abs(out['fusion']-oldcsv[:,2:8]))<.001
        assert anchors==np.loadtxt(O/f'{name}_anchors.csv',delimiter=',',skiprows=1)[:,-1].sum()
    if name=='legs':
        err=abs(out['fusion'][valid]-old['dof'][valid])
        print('legacy replay max error',err.max(axis=0))
        assert err.max()<.01
    assert np.max(abs(out['pose'][valid,1:3]-out['fusion'][valid,1:3]))==0
    np.savez(B/f'{name}.npz',**out,valid=valid,seg=seg,anchors=anchors)
    vals=np.hstack(list(out.values()));vals[~valid]=np.nan
    np.savetxt(B/f'{name}.csv',np.c_[np.arange(len(z))/30,valid,vals],delimiter=',',fmt='%.7f',
        header='time_s,valid,'+','.join(m+'_'+k for m in out for k in 'x y z roll pitch yaw'.split()),comments='')
    print(name,len(z),valid.sum(),anchors,flush=True)

def real_stats():
    rows=[];turns=[]
    for name in sources:
        d=np.load(B/f'{name}.npz');mask=d['valid'];seg=d['seg']
        p,f=d['pose'],d['fusion']
        dy=abs(wrap(p[:,5]-f[:,5]));dx=abs(p[:,0]-f[:,0])
        adj=mask[1:]&mask[:-1]&(seg[1:]==seg[:-1])
        row=dict(clip=name,frames=len(p),valid=int(mask.sum()),anchors=int(d['anchors']),
                 yaw_gap=dy[mask].mean(),yaw_p95=np.percentile(dy[mask],95),yaw_over90=int(sum(dy[mask]>90)),
                 peak_gap_s=np.where(mask,dy,-1).argmax()/30,depth_gap_mmd=dx[mask].mean())
        for m,a in [('pose',p),('fusion',f)]:
            y=abs(wrap(np.diff(a[:,5])))[adj]
            row[m+'_peak_step_deg']=y.max()
            row[m+'_jumps45']=int(sum(y>45))
            row[m+'_depth_span_mmd']=np.ptp(a[mask,0])
            windows={'real90':[(10,13),(76,79)],'real85':[(54,57)],'legs':[(262,263)]}
            for start,end in windows.get(name,[]):
                u=a[start*30:end*30+1,5]
                turns.append(dict(clip=name,head=m,begin=start,end=end,net=u[-1]-u[0],peak=abs(np.diff(u)).max(),
                                  peak_s=start+(1+abs(np.diff(u)).argmax())/30))
        rows.append(row);print(row)
    save('real.csv',rows);save('turns.csv',turns)

def evaluate(group):
    rows=[]
    def trial(label,z,box,scores,t,A,v):
        y=six(t,A)[:,5]
        variants={'pose':None,'fusion':v}
        if group in ('test65','crop'):
            variants['shift']=np.roll(v,len(v)//2,axis=0)
        for m,feat in variants.items():
            r,x,_=run(z,box,scores,feat)
            yy=six(t,r)[:,5]
            e=angle(r,A);ye=abs(wrap(yy-y))
            dx=x*.105+t[:,2]
            def normalized_track(u):
                return displacement(np.c_[u,np.zeros((len(u),2))])['position_return'][:,0]
            norm_mae=np.mean(abs(normalized_track(x)-normalized_track(-t[:,2])))
            rows.append(dict(clip=label,model=m,n=len(z),rotation=e.mean(),yaw=ye.mean(),
                 over90=100*np.mean(ye>90),depth_mm=abs(dx).mean()*1000,
                 halfsec_mm=abs(dx[15:]-dx[:-15]).mean()*1000,depth_norm=norm_mae,
                 detected=int(sum(scores>0))))
    if group=='test65':
        data=np.load(O/'jepa/audit/synthetic.npz')
        cfg=json.loads((O/'distill/full.json').read_text())
        assert list(data['ids'])==[c['id'] for c in cfg]
        for i,truth in zip(data['ids'],data['truth']):
            a=dict(np.load(W/f'dino_ab_cuda/{i}.npz'))
            trial(i,a['z'],a['box'],a['scores'],truth[:,:3],truth[:,3:].reshape(-1,3,3),a['v'])
    elif group=='legacy14':
        clips=[(15,*map(int,path.stem.split('_')),path) for path in sorted((W/'test15').glob('*.npz'))]
        clips += [(11,f,0,W/(s+'.npz')) for f,s in [(5940,'deep11'),(4500,'check11'),(2160,'final11')]]
        for k,f,side,path in clips:
            a=dict(np.load(path))
            t,A=target(k,np.arange(f,f+180),side*np.pi/2)
            if k==15:
                v=np.load(path.with_suffix('.npy'))
            else:
                from multiview_eval import tokens,video
                src={5940:O/'deep11.mp4',4500:W/'check11.mp4',2160:W/'final11.mp4'}[f]
                v=tokens(video(src,a['crops'])[:,:,:,::-1].copy())
            trial(path.stem,a['points'],a['box'],a['scores'],t*.105,A,v)
    elif group=='crop':
        for path in sorted((W/'fixedfov').glob('*.npz')):
            if path.name.count('.')!=1:continue
            a=dict(np.load(path))
            for i,j in runs(a['scores']>0):
                if j-i<17:continue
                s=slice(i,j)
                trial(path.stem+'@'+str(i),a['z'][s],a['box'][s],a['scores'][s],(a['xyz'][s]-a['xyz'][i])*.105,a['R'][s],a['v'][s])
    else:raise ValueError(group)
    save(group+'.csv',rows)
    stats=[]
    for metric in ['rotation','yaw','over90','depth_mm','halfsec_mm','depth_norm']:
        p,f=[np.array([r[metric] for r in rows if r['model']==m]) for m in ['pose','fusion']]
        d=f-p
        row=dict(metric=metric,n=len(p),pose=p.mean(),fusion=f.mean(),diff=d.mean(),wins=int((d<0).sum()))
        if group in ('test65','crop'):
            row['shift']=np.mean([r[metric] for r in rows if r['model']=='shift'])
        if group=='test65':
            boot=np.random.default_rng(216).choice(d,size=(20000,len(d))).mean(1)
            row['lo'],row['hi']=np.percentile(boot,[2.5,97.5])
        stats.append(row);print(group,metric,np.round(list(row.values())[1:],3))
    save(group+'_mean.csv',stats)

if __name__=='__main__':
    for key in sys.argv[1:]:
        if key in sources:real(key)
        elif key=='summary':real_stats()
        else:evaluate(key)
