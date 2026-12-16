"""Contact-aware VMD recombination. All evaluation uses the original 192 candidate sets."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'
import mix as M
from mix import H,W,P,N,L,nn,torch,v,pack,np,json,subprocess
torch.set_num_threads(2)
def contact(f):
    feet=f[...,15:17,:]
    d=np.linalg.norm(np.diff(feet[...,::2],axis=-3),axis=-1)*30
    d=np.concatenate([d[...,:1,:],d],axis=-2)
    return np.clip((.14-feet[...,1])/.03,0,1)*np.clip((.5-d)/.4,0,1)
def phase_score(f,opts):
    a=contact(f);b=contact(M.coords[opts])
    diff=abs(a-b).mean((1,2))
    start=a[:4].mean(0);end=b[:,-4:].mean(1)
    common=(start*end).max(1)
    rel=lambda p:p[...,15,::2]-p[...,16,::2]
    sep=np.linalg.norm(rel(f[:3]).mean(0)-rel(M.coords[opts,-3:]).mean(1),axis=1)
    # Favor compatible contacts without insisting on a planted foot during genuine jumps.
    return .6*diff+.5*(np.minimum(start.max(),end.max(1))-common)+.9*sep*(.3+np.minimum(start.min(),end.min(1)))
def smooth(t):
    x=np.clip(t,0,1)
    return x*x*x*(10+x*(-15+6*x))
def fixed(a,b,step=True):
    # Work in metric coordinates. Horizontally translate the entire incoming clip; keep its rotations.
    p=a[-N:];q=M.align(a,b)
    feet=lambda m:np.stack((m[:,53:56],m[:,80:83]),axis=1)*.105
    A=feet(p);B=feet(q[:N])
    def pin(y):
        return np.clip((.046-y[...,1])/.027,0,1)*np.clip((.50-np.linalg.norm(np.gradient(y[...,::2],axis=0),axis=-1)*30)/.4,0,1)
    ca,cb=pin(A),pin(B)
    left,right=ca[:3].mean(0),cb[-3:].mean(0)
    shared=left*right
    diff=A[:2].mean(0)-B[-2:].mean(0)
    diff[:,1]=0
    strength=shared+.28*(ca*cb).mean(0)
    anchor=int(np.argmax(strength-.065*np.linalg.norm(diff,axis=1)))
    offset=diff[anchor]*min(1.,strength[anchor]*2.2)
    offset*=min(1.,.165/(np.linalg.norm(offset)+1.e-6))
    for k,_ in M.groups:q[:,k:k+3]+=offset/.105
    B=feet(q[:N])
    c=M.join(a,b)
    c[len(a):]=q[N:]
    z=c[len(a)-N:len(a)]
    t=np.linspace(0,1,N);alpha=(t*t*(3-2*t))[:,None]
    z[:,10:13]=p[:,10:13]*(1-alpha)+q[:N,10:13]*alpha
    for leg,k in enumerate([53,80]):
        f=A[:,leg];g=B[:,leg]
        m=alpha.copy()
        stanceA=left[leg]>.52
        stanceB=right[leg]>.52
        if stanceA and stanceB:
            m=smooth((t-.05)/.90)[:,None]
            start=f[:2].mean(0);end=g[-2:].mean(0)
            start[1]=max(start[1],0);end[1]=max(end[1],0)
            r=(1-m)*start+m*end
            dist=np.linalg.norm((start-end)[::2])
            # When the two ankling anchors differ, model one swing, only if another foot is planted.
            if step and dist>.045 and leg!=anchor and shared[anchor]>.45:
                lift=min(.072,.035+.12*dist)
                r[:,1]+=lift*np.sin(np.pi*t)**2
            # Restore actual endpoints, easing into the locked areas.
            inward=smooth(t/.22)*smooth((1-t)/.22)
            r=r*inward[:,None]+(f*(1-m)+g*m)*(1-inward[:,None])
        else:
            if stanceA:m=smooth((t-.13)/.84)[:,None]
            if stanceB:m=smooth((t-.03)/.84)[:,None]
            r=f*(1-m)+g*m
        z[:,k:k+3]=r/.105
    return c
def floor_fix(a):
    # Correct the ankle target using the actual bind-pose toe lever under foot rotation.
    # A tapered raised-cosine envelope includes 5 frames outside the seam.
    z=a.copy()
    t=np.arange(len(z))
    for k,sign in [(53,1.),(80,-1.)]:
        q=v.unit(z[:,k+3:k+7].astype(float))
        toe=v.rotate(q,np.array([sign*.03351627,-.09730570,-.1312450]))[:,1]
        height=.09969475+.105*z[:,k+1]+toe
        add=np.maximum(0,.0015-height)
        padded=np.pad(add,4,mode='edge')
        envelope=np.maximum.reduce([padded[4+j:4+j+len(z)]*(.5+.5*np.cos(j*np.pi/5)) for j in range(-4,5)])
        z[:,k+1]+=envelope/.105
    return z
def final(a,b):
    z=fixed(a,b,True)
    h=len(a)-N
    p=z[h-5:h+N+5].copy()
    # Smooth joint position tracks locally; keep fast limb rotations and preserve the original endpoints.
    w=smooth(np.arange(len(p))/5)*smooth(np.arange(len(p))[::-1]/5)
    for k,_ in M.groups:
        j=p[:,k:k+3]
        smooth_j=np.vstack([j[:1],.25*j[:-2]+.5*j[1:-1]+.25*j[2:],j[-1:]])
        j+=(smooth_j-j)*w[:,None]
    p+=(floor_fix(p)-p)*w[:,None]
    z[h-5:h+N+5]=p
    return z
def rig(a):
    a.astype('<f4').tofile(P/'fixed_trial.raw')
    s=(H.parent/'motion/rig.cjs').read_text()
    s=s[:s.index('const all=')]+"""{
 const id='fixed_trial',b=fs.readFileSync('recombine/fixed_trial.raw')
 data=new Float32Array(b.buffer,b.byteOffset,b.byteLength/4)
"""+s[s.index(' const n=data.length/87,out='):]
    s=s.replace("path.resolve(__dirname,'../../work')","process.cwd()").replace("'motion',id","'recombine',id")
    s=s.replace('return {bones,bind,orig,model,home,map}',"map.LToe=bones.LToe0;map.RToe=bones.RToe0;return {bones,bind,orig,model,home,map}")
    s=s.replace("const id='fixed_trial'","joints.push('LToe','RToe');const id='fixed_trial'").replace('n*51','n*57').replace('j<17','j<19').replace('i*51+3*j','i*57+3*j')
    (P/'fixed_trial.cjs').write_text(s)
    subprocess.run(['node',str(P/'fixed_trial.cjs')],check=True)
    return np.fromfile(P/'fixed_trial.bin','f').reshape(-1,19,3)
def stats(a):
    # All windows include 5 frames on either side of the join. Keep original evaluation masks.
    speed=np.linalg.norm(np.diff(a[:,:,:17],axis=1),axis=-1)*30
    acc=np.linalg.norm(np.diff(a[:,:,:17],n=2,axis=1),axis=-1)*900
    feet=a[:,:,15:17];h=feet[...,1]
    near=(h[:,:-1]<.125)&(h[:,1:]<.125)
    slip=np.linalg.norm(np.diff(feet[...,::2],axis=1),axis=-1)*30
    mask=near[:,5:19]
    ss=slip[:,5:19][mask]
    toe=a[:,5:20,17:19,1]
    return dict(accel_mean=float(acc[:,4:19].mean()),accel_p95=float(np.percentile(acc[:,4:19],95)),accel_p99=float(np.percentile(acc[:,4:19],99)),peak_speed=float(speed[:,5:19].max((1,2)).mean()),max_speed=float(speed.max()),near_floor_frames=int(mask.sum()),low_foot_speed=float(ss.mean()),slide_proxy_pct=float((ss>.20).mean()*100),toe_below_0_pct=float((toe<0).mean()*100),toe_below_2cm_pct=float((toe<-.02).mean()*100),toe_min_m=float(toe.min()),ankle_min_m=float(h[:,5:20].min()),ankle_below_0=int((h[:,5:20]<0).sum()),speed_gt8_joins=int((speed.max((1,2))>8).sum()),foot_speed_p99=float(np.percentile(slip[:,5:19],99)),hip_speed_p95=float(np.percentile(speed[:,5:19,11:13],95)))
def load():
    M.dataset()
    st=torch.load(H/'scorer.pt',weights_only=True,map_location='cpu')
    assert st['train']==M.train and st['internal_test']==M.test
    m=nn.Sequential(nn.Linear(68,48),nn.SiLU(),nn.Linear(48,16),nn.SiLU(),nn.Linear(16,1))
    m.load_state_dict(st['state']);m.eval()
    left=np.where((M.source[:-1]==M.source[1:])&np.isin(M.source[:-1],M.train)&(np.diff(M.start)==12))[0]
    for _ in range(2):M.rng.choice(left,96000)
    return m
def trial(m):
    picks=np.where(np.isin(M.source,M.test))[0]
    rows=[];meta=[];windows=[]
    names=['hybrid','phase','lock','phase_lock','phase_lock_step','final','source']
    baseline=json.loads((H/'pairs.json').read_text())
    for z,i in enumerate(M.rng.choice(picks,192,replace=False)):
        opts=M.rng.choice(picks[M.source[picks]!=M.source[i]],128,replace=False)
        s,x=M.score(m,i,opts);s=s-2*x[:,:17].mean(1)
        j=opts[s.argmax()];k=opts[(s-phase_score(M.coords[i],opts)).argmax()]
        ref=[int(M.source[i]),int(M.start[i]),int(M.source[j]),int(M.start[j])]
        assert ref==baseline[4*z+3]
        meta.append(ref+[int(M.source[k]),int(M.start[k])])
        a,b,d=M.take(i,True),M.take(j),M.take(k)
        for q in [M.join(a,b),M.join(a,d),fixed(a,b,False),fixed(a,d,False),fixed(a,d,True),final(a,d)]:windows.append(q[85:110])
        windows.append(M.raw[M.source[i]][M.start[i]-5:M.start[i]+20].copy())
    a=rig(np.concatenate(windows)).reshape(-1,len(names),25,19,3)
    scores={name:stats(a[:,i]) for i,name in enumerate(names)}
    for name in ['hybrid','source']:
        for k,r in json.loads((H/'metrics.json').read_text())[name].items():
            assert np.isclose(scores[name][k],r,rtol=1.e-5)
    print(json.dumps(scores,indent=2))
    (H/'fixed_metrics.json').write_text(json.dumps(scores,indent=2))
    (H/'fixed_pairs.json').write_text(json.dumps(meta))

def demo(m):
    picks=np.where(np.isin(M.source,M.train))[0]
    i=M.rng.choice(picks)
    a=M.take(i,True);f=M.coords[i]
    history=[[int(M.source[i]),int(M.start[i]-90)]]
    for _ in range(6):
        opts=M.rng.choice(picks[~np.isin(M.source[picks],[q[0] for q in history])],512,replace=False)
        s,x=M.score(m,i,opts)
        j=opts[(s-2*x[:,:17].mean(1)-phase_score(f,opts)).argmax()]
        a=final(a,M.take(j))
        history.append([int(M.source[j]),int(M.start[j])])
        f=M.coords_for_tail(j)
        i=np.stack([f[7],(f[12]-f[2])*.5,f[0],f[-1]])
    d=a[0,10:13].copy();d[1]=0
    for k,_ in M.groups:a[:,k:k+3]-=d
    a=floor_fix(a)
    out=M.synth(a)
    tracks,end,dupes=v.read(out)
    assert end+1==len(a) and not dupes and len(tracks)==18
    check=pack(tracks,len(a))
    for k,_ in M.groups:assert np.max(abs(a[:,k:k+3]-check[:,k:k+3]))<1e-4
    for k in M.qs:assert np.min(abs((v.unit(a[:,k:k+4])*check[:,k:k+4]).sum(1)))>.99999
    info=v.extract(out)[1]
    body=rig(check)
    assert np.isfinite(body).all()
    info['clips']=history;info['ankle_y_min_m']=float(body[:,15:17,1].min());info['toe_y_min_m']=float(body[:,17:19,1].min());info['max_joint_speed_m_s']=float(np.linalg.norm(np.diff(body[:,:17],axis=0),axis=-1).max()*30)
    info['seams']=stats(np.stack([body[h-5:h+20] for h in range(90,541,90)]))
    check.astype('<f4').tofile(P/'demo_fixed.raw');body[:,:17].astype('<f4').tofile(P/'demo_fixed.bin')
    (H/'demo_fixed.json').write_text(json.dumps(info,indent=2))
    (H/'demo_fixed.vmd').write_bytes(out)
    print(info)
if __name__=='__main__':
    m=load();trial(m);demo(m)
