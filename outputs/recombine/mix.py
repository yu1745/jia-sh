"""Learn cross-clip transition compatibility using only the 105 training sources."""
import sys,json,struct,subprocess,os,csv
from pathlib import Path
import numpy as np, torch
from torch import nn
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'recombine';P.mkdir(exist_ok=True)
sys.path.insert(0,str(H.parent/'scale10k'))
sys.path.insert(0,str(H.parent))
import vmd6 as v
from prepare import pack
os.chdir(W)
N=15;L=105
groups=[(10,3),(53,3),(80,3)]
qs=[13,17,21,25,29]+[k+i for k in (33,60) for i in [0,4,8,12,16,23]]
ids=[1,3,4,5,6,7,8,9,10]+list(map(int,json.loads((H.parent/'token_scale/sources.json').read_text())))
assert len(ids)==105 and not set(ids)&{11,12,15}
seed=411
rng=np.random.default_rng(seed);rng.shuffle(ids)
torch.manual_seed(seed);torch.set_num_threads(3)
train=ids[:85];test=ids[85:]
def dataset():
    global coords,source,start,raw,desc
    raw={};c=[];source=[];start=[]
    for i in ids:
        a=np.memmap(W/f'scale10k/{i}.raw','f',mode='r').reshape(-1,87)
        j=np.memmap(W/f'scale10k/{i}.bin','f',mode='r').reshape(-1,17,3)
        raw[i]=a
        for t in range(L,len(a)-L-15,12):
            b=a[t-90:t+L]
            if abs(b[:,11]).max()>6 or np.linalg.norm(np.diff(b[:,10:13],axis=0),axis=-1).max()>1:continue
            if max(np.linalg.norm(b[:,k:k+3]-b[:,10:13],axis=1).max() for k in (53,80))>16:continue
            f=j[t:t+N].copy()
            if np.linalg.norm(np.diff(f[:,[9,10,15,16]],axis=0),axis=2).max()>.42:continue
            source.append(i);start.append(t);c.append(f)
    coords=np.stack(c);source=np.array(source);start=np.array(start)
    rel=coords.copy();rel[:,:,:,[0,2]]-=coords[:,7:8,11:13].mean(2,keepdims=True)[:,:,:,[0,2]]
    desc=np.stack([rel[:,7],(rel[:,12]-rel[:,2])*.5,rel[:,0],rel[:,-1]],axis=1)
def feat(a,b):
    return np.linalg.norm(desc[a]-desc[b],axis=-1).reshape(len(a),-1)
def geometric_cost(i,j):
    # Approximate a 15-frame blend in Cartesian space for inexpensive training labels.
    a,b=coords[i],coords[j].copy()
    d=a[:,7,11:13].mean(1)-b[:,7,11:13].mean(1)
    d[:,1]=0;b+=d[:,None,None]
    u=np.linspace(0,1,N,dtype=np.float32)[None,:,None,None]
    c=a+(b-a)*u*u*(3-2*u)
    ac=np.linalg.norm(np.diff(c,n=2,axis=1),axis=-1).mean((1,2))*900
    f=c[:,:,15:17]
    low=(f[:,:-1,:,1]<.125)&(f[:,1:,:,1]<.125)
    slip=(np.linalg.norm(np.diff(f[...,::2],axis=1),axis=-1)*low).mean((1,2))*30
    return ac*.075+slip*1.25
def train_model():
    left=np.where((source[:-1]==source[1:])&np.isin(source[:-1],train)&(np.diff(start)==12))[0]
    idx=rng.choice(left,96000)
    other=rng.choice(left,len(idx))
    XX=feat(idx,other)
    yy=np.concatenate([geometric_cost(aa,bb) for aa,bb in zip(np.array_split(idx,96),np.array_split(other,96))])
    x=torch.from_numpy(XX).float()
    y=torch.from_numpy(yy).float()
    m=nn.Sequential(nn.Linear(68,48),nn.SiLU(),nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for it in range(600):
        k=torch.randint(len(y),(512,))
        loss=nn.functional.smooth_l1_loss(m(x[k]).flatten(),y[k])
        opt.zero_grad();loss.backward();opt.step()
    torch.save(dict(state=m.state_dict(),train=train,internal_test=test),H/'scorer.pt')
    print('trained',len(coords),loss.item(),sum(p.numel() for p in m.parameters()),flush=True)
    return m.eval()
def align(a,b):
    b=b.copy()
    d=a[-N+7,10:13]-b[7,10:13];d[1]=0
    for k,_ in groups:b[:,k:k+3]+=d
    return b
def join(a,b):
    b=align(a,b)
    c=np.vstack([a,b[N:]])
    z=c[len(a)-N:len(a)]
    u=np.linspace(0,1,N);alpha=u*u*(3-2*u)
    for k,_ in groups:
        z[:,k:k+3]+=(b[:N,k:k+3]-z[:,k:k+3])*alpha[:,None]
    for k in qs:z[:,k:k+4]=v.mix(z[:,k:k+4],b[:N,k:k+4],alpha)
    return c
def synth(a):
    # Flatten the root hierarchy into center translation and absolute lower/upper rotations.
    slots=[('センター',10,None),(v.LOW,None,13),(v.HIGH,None,17),(v.CHEST,None,21),('首',None,25),('頭',None,29)]
    for k,s in [(33,'左'),(60,'右')]:
        slots += [(s+name,None,k+4*i) for i,name in enumerate(['肩','腕','ひじ','手首','足'])]
        slots.append((s+'足ＩＫ',k+20,k+23))
    curve=bytes([20]*8+[107]*8)
    curve=b''.join(curve[i:]+bytes(i) for i in range(4))
    out=[struct.pack('<30s20sI',b'Vocaloid Motion Data 0002',b'TokenMix',len(a)*len(slots))]
    for name,p,r in slots:
        q=v.unit(a[:,r:r+4].astype(float)) if r else np.tile([0.,0.,0.,1.],(len(a),1))
        q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
        for t in range(len(a)):
            pos=a[t,p:p+3] if p else (0,0,0)
            out.append(v.KEY.pack(name.encode('cp932'),t,*pos,*q[t],curve))
    return b''.join(out)+bytes(20)
def rig(a):
    a.astype('<f4').tofile(P/'trial.raw')
    s=(H.parent/'motion/rig.cjs').read_text()
    s=s[:s.index('const all=')]+"""{
 const id='trial',b=fs.readFileSync('recombine/trial.raw')
 data=new Float32Array(b.buffer,b.byteOffset,b.byteLength/4)
"""+s[s.index(' const n=data.length/87,out='):]
    s=s.replace("path.resolve(__dirname,'../../work')","process.cwd()").replace("'motion',id","'recombine',id")
    (P/'trial.cjs').write_text(s)
    subprocess.run(['node',str(P/'trial.cjs')],check=True)
    return np.fromfile(P/'trial.bin','f').reshape(-1,17,3)
def take(i,prev=False):
    a=raw[source[i]]
    return a[start[i]-90:start[i]+N].copy() if prev else a[start[i]:start[i]+L].copy()
def score(m,i,opts):
    if isinstance(i,np.ndarray):x=np.linalg.norm(desc[opts]-i,axis=-1).reshape(len(opts),-1)
    else:x=feat(np.full_like(opts,i),opts)
    with torch.no_grad():s=m(torch.from_numpy(x).float()).flatten().numpy()
    return -s,x
def trial(m):
    picks=np.where(np.isin(source,test))[0];windows=[];meta=[]
    for i in rng.choice(picks,192,replace=False):
        opts=rng.choice(picks[source[picks]!=source[i]],128,replace=False)
        s,x=score(m,i,opts)
        for k in (0,x[:,:17].mean(1).argmin(),s.argmax(),(s-2*x[:,:17].mean(1)).argmax()):
            j=opts[k]
            windows.append(join(take(i,True),take(j))[85:110])
            meta.append([int(source[i]),int(start[i]),int(source[j]),int(start[j])])
        windows.append(raw[source[i]][start[i]-5:start[i]+20].copy())
    a=rig(np.concatenate(windows)).reshape(-1,5,25,17,3)
    speed=np.linalg.norm(np.diff(a,axis=2),axis=-1)*30
    accel=np.linalg.norm(np.diff(a,n=2,axis=2),axis=-1)*900
    feet=a[:,:,:,15:17];h=feet[...,1]
    near=(h[:,:,:-1]<.125)&(h[:,:,1:]<.125)
    slip=np.linalg.norm(np.diff(feet[...,::2],axis=2),axis=-1)*30
    result={}
    for i,name in enumerate(['random','nearest','learned','hybrid','source']):
        mask=near[:,i,5:19]
        ss=slip[:,i,5:19][mask]
        result[name]=dict(accel_mean=float(accel[:,i,4:19].mean()),accel_p95=float(np.percentile(accel[:,i,4:19],95)),peak_speed=float(speed[:,i,5:19].max((1,2)).mean()),near_floor_frames=int(mask.sum()),low_foot_speed=float(ss.mean()),slide_proxy_pct=float((ss>.20).mean()*100))
    print(result,flush=True)
    (H/'metrics.json').write_text(json.dumps(result,indent=2))
    (H/'pairs.json').write_text(json.dumps(meta))
def coords_for_tail(j):
    f=np.fromfile(W/f'scale10k/{source[j]}.bin','f').reshape(-1,17,3)[start[j]+90:start[j]+105].copy()
    f[:,:,[0,2]]-=f[7,11:13].mean(0)[[0,2]]
    return f
def generate(m):
    picks=np.where(np.isin(source,train))[0]
    i=rng.choice(picks)
    a=take(i,True)
    history=[[int(source[i]),int(start[i]-90)]]
    for _ in range(6):
        opts=rng.choice(picks[~np.isin(source[picks],[q[0] for q in history])],512,replace=False)
        s,x=score(m,i,opts)
        j=opts[(s-2*x[:,:17].mean(1)).argmax()]
        a=join(a,take(j))
        history.append([int(source[j]),int(start[j])])
        f=coords_for_tail(j)
        i=np.stack([f[7],(f[12]-f[2])*.5,f[0],f[-1]])
    d=a[0,10:13].copy();d[1]=0
    for k,_ in groups:a[:,k:k+3]-=d
    vmd=synth(a)
    tracks,end,dupes=v.read(vmd)
    assert end+1==len(a) and not dupes and len(tracks)==18
    check=pack(tracks,len(a))
    for k,_ in groups:assert np.max(abs(a[:,k:k+3]-check[:,k:k+3]))<1e-4
    for k in qs:assert np.min(abs((v.unit(a[:,k:k+4])*check[:,k:k+4]).sum(1)))>.99999
    info=v.extract(vmd)[1]
    body=rig(check)
    assert np.isfinite(body).all()
    info['clips']=history;info['ankle_y_min_m']=float(body[:,15:17,1].min());info['max_joint_speed_m_s']=float(np.linalg.norm(np.diff(body,axis=0),axis=-1).max()*30)
    check.astype('<f4').tofile(P/'demo.raw');body.astype('<f4').tofile(P/'demo.bin')
    (H/'demo.json').write_text(json.dumps(info,indent=2))
    (H/'demo.vmd').write_bytes(vmd)
    print(info)
if __name__=='__main__':
    dataset();m=train_model();trial(m);generate(m)

