"""Read-only checks on the deployed model and existing test clips. No optimization."""
import json, csv, sys
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parents[1]
W=O.parent/'work'
B=O/'dino_ab'

def head():
    import cv2,onnx,onnxruntime as ort
    from onnx import helper,TensorProto,numpy_helper
    from rtmpose import detect
    g=onnx.load(W/'rtm.onnx')
    mats=[numpy_helper.to_array(next(t for t in g.graph.initializer if t.name==node.input[1]))
          for node in g.graph.node[-2:]]
    assert all(n.op_type=='MatMul' and n.input[0]=='687' for n in g.graph.node[-2:])
    mat=np.concatenate(mats,axis=1).astype('d')
    print('rank, condition',np.linalg.matrix_rank(mat),np.linalg.cond(mat))
    inv=np.linalg.pinv(mat)
    for k in ('687','625','624'):
        g.graph.output.append(helper.make_tensor_value_info(k,TensorProto.FLOAT,None))
    opt=ort.SessionOptions();opt.intra_op_num_threads=3
    s=ort.InferenceSession(g.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    class Readout:
        def run(self,keys,inputs):
            x,y,h,j,f=s.run(None,inputs)
            recon=np.concatenate([x,y],-1)@inv
            errors.append(np.linalg.norm(recon-h)/np.linalg.norm(h))
            return x,y
    cap=cv2.VideoCapture(str(W/'dino_new30.mp4'))
    data=np.load(W/'dino_new.npz')
    errors=[];offset=[]
    for i in [0,450,895,1500,2650,3208,3650,3720]:
        cap.set(1,i);ok,img=cap.read();assert ok
        x,y,L=data['crops'][i]
        crop=cv2.warpAffine(img,np.array([[L/224,0,x-L/2],[0,L/224,y-L/2]]),(224,224),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        p=detect(Readout(),crop)
        offset.append(np.max(abs(p[:,:2]-data['z'][i,:,:2])))
    cap.release()
    print([(a.name,a.shape) for a in s.get_outputs()])
    print('relative reconstruction errors',np.array(errors),'max coordinate change',max(offset))

def forward_bend(j):
    # Rig stores distance from camera as +z. Neutral eyes point toward -z.
    spine=j[:,5:7].mean(1)-j[:,11:13].mean(1)
    left=j[:,11]-j[:,12]
    facing=np.stack([left[:,2],-left[:,0]],1)
    length=np.linalg.norm(facing,axis=1)
    lin=(spine[:,[0,2]]*facing).sum(1)/np.maximum(length,1e-6)
    return np.where(length>.06,np.degrees(np.arctan2(lin,spine[:,1])),np.nan)

def inventory():
    rows=[];total=0
    for c in json.loads((O/'lexicon/split.json').read_text()):
        if c['role']!='train':continue
        path=W/('sixh/motion' if c['id']>=10000 else 'scale10k')/f"{c['id']}.bin"
        j=np.fromfile(path,'f').reshape(-1,17,3)
        total+=1
        lean=forward_bend(j)
        for deg in (30,45,60):
            mask=(lean>=deg)&(lean<=110)
            for i,k in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2):
                if k-i>=12:rows.append(dict(clip=c['id'],threshold=deg,start=i,end_exclusive=k,n=k-i,peak=lean[i:k].max(),hash=c['hash']))
    from dino_ab import save
    save('bend_inventory.csv',rows)
    for deg in (30,45,60):
        x=[r for r in rows if r['threshold']==deg]
        print('train',total,deg,'clips',len(set(z['clip'] for z in x)),'hash',len(set(z['hash'] for z in x)),'runs',len(x),'frames',sum(z['n'] for z in x))

def study():
    from dino_ab import angle,nets,infer,save,wrap
    import torch
    data=np.load(O/'jepa/audit/synthetic.npz')
    cfg=json.loads((O/'distill/full.json').read_text())
    def yaw(r):return np.rad2deg(np.arctan2(r[...,0,2],r[...,2,2]))
    rows=[];real=[]
    for i,t,c in zip(data['ids'],data['truth'],cfg):
        assert c['id']==i
        a=dict(np.load(W/f'dino_ab_cuda/{i}.npz'))
        r=t[:,3:].reshape(-1,3,3)
        j=np.fromfile(W/f'sixh/motion/{i}.bin','f').reshape(-1,17,3)[c['start']:c['start']+len(t)]
        lean=forward_bend(j)
        for m,vis in [('pose',None),('fusion',a['v'])]:
            p=infer(nets[m],a['z'],a['box'],vis)[1]
            e=angle(p,r)
            d=wrap(np.diff(yaw(p)));dt=wrap(np.diff(yaw(r)))
            accel=np.r_[np.nan,abs(wrap(np.diff(d))),np.nan]
            residual=np.r_[np.nan,abs(wrap(np.diff(d-dt))),np.nan]
            for f in range(len(t)):
                rows.append(dict(clip=i,frame=f,model=m,lean=lean[f],yaw=abs(yaw(r[f])),
                  error=e[f],yaw_err=abs(wrap(yaw(p[f])-yaw(r[f]))),accel=accel[f],residual=residual[f]))
    a={k:np.array([r[k] for r in rows]) for k in rows[0]}
    print('lean percentiles',np.nanpercentile(a['lean'],[1,10,50,90,95,99]))
    groups={'frontal':(a['yaw']<30)&(abs(a['lean'])<20),
            'side':(a['yaw']>=60)&(a['yaw']<=120),
            'forward30':(a['lean']>=30)&(a['lean']<=110),'forward45':(a['lean']>=45)&(a['lean']<=110),
            'tilt30':abs(a['lean'])>=30}
    out=[]
    for name,g in groups.items():
        for m in ['pose','fusion']:
            mask=g&(a['model']==m)
            if mask.any():
                z=dict(group=name,model=m,n=mask.sum(),clips=len(set(a['clip'][mask])))
                z.update({k:np.nanmean(a[k][mask]) for k in ['error','yaw_err','accel','residual']})
                out.append(z);print(name,m,np.round(list(z.values())[2:],3))
    save('rtm_conditions.csv',out)
    for nm in ['real90','real85','new','legs']:
        q=np.load(B/f'{nm}.npz')
        good=q['valid']
        ok=good[:-2]&good[1:-1]&good[2:]&(q['seg'][:-2]==q['seg'][2:])
        for m in ['pose','fusion']:
            dd=abs(wrap(np.diff(wrap(np.diff(q[m][:,5])))))[ok]
            real.append(dict(clip=nm,model=m,mean=dd.mean(),p95=np.percentile(dd,95),p99=np.percentile(dd,99),spikes=int(sum(dd>15))))
            print(nm,m,np.round(list(real[-1].values())[2:],3))
    save('rtm_smooth.csv',real)
if __name__=='__main__':
    head()
    inventory()
    study()
