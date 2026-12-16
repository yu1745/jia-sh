"""Counterfactual propagation through the frozen motion-only 6DoF readout."""
from report import *
import sys
sys.path.insert(0,str(H.parent/'motion'))
sys.path.insert(1,str(H.parent))
from evaluate import load_net
from motion import torch,observe,ortho,angle,center,dev
from scipy.spatial.transform import Rotation
from vmd6 import displacement
jobs=json.loads((H.parent/'portrait_gpu/jobs.json').read_text())[16:48]
W=H.parents[1]/'work/motion'
def tensor(x):return torch.as_tensor(np.asarray(x),device=dev,dtype=torch.float32)
def inputs(c):
    k=c['id'];a=c['theta'];co,si=np.cos(a),np.sin(a)
    M=np.array([[co,0,si],[0,1,0],[-si,0,co]])
    sl=slice(c['start'],c['start']+100)
    j=np.fromfile(W/f'{k}.bin','f').reshape(-1,17,3)[sl]@M.T
    lab=np.load(H.parent/f'labels/{k}.npz')
    p=lab['position'][sl]@M.T*.105
    r=M@Rotation.from_quat(lab['rotation_xyzw'][sl]).as_matrix()
    return j,p-p[:1],r
def euler(r):
    return torch.stack([torch.atan2(r[...,1,0],r[...,1,1]),torch.asin(r[...,1,2].clamp(-1,1)),-torch.atan2(r[...,0,2],r[...,2,2])],-1).rad2deg()
def wrap(x):return ((x+180)%360-180).abs()
def ros(p):return torch.stack([-p[...,2],p[...,0],p[...,1]],-1)
def normalize(p):return p/p.abs().amax(1,keepdim=True).clamp_min(1e-8)
def ret(p):
    u=p.cpu().numpy()
    return tensor([displacement(a)['position_return'] for a in u])
def metrics(p,r,refp,refr):
    d=angle(r,refr)
    return torch.cat([d.mean(1,keepdim=True),wrap(euler(r)-euler(refr)).mean(1),1000*(p-refp).abs().mean(1),(normalize(p)-normalize(refp)).abs().mean(1),(ret(p)-ret(refp)).abs().mean((1,2))[:,None]],1)
def runhead(net,z,c):
    # All conditions use identical center velocity. Only local joints change.
    n=len(z)
    v=torch.diff(c,dim=1,prepend=c[:,:1])*30
    obs=(torch.cat([z,z[:,-1:].expand(-1,20,-1,-1)],1).flatten(2),torch.nn.functional.pad(v,(0,0,0,20)),torch.zeros(n,120,dtype=torch.bool,device=dev))
    p,r=net(*obs)
    return ros(p[:,:100]),ortho(r[:,:100])
@torch.no_grad()
def analyze(tag):
    j,p,r=map(tensor,zip_arrays)
    c=center(j)
    gt=j-c.unsqueeze(2)
    assert (j[:,:,11:13].mean(2)-j[:,:1,11:13].mean(2)-p).abs().max()<1e-4
    pred=[]
    for seed in SEEDS:
        a,b=load(tag,seed)
        assert np.max(abs(gt.cpu().numpy()-b))<2e-6
        pred.extend(a)
    x=tensor(np.concatenate(pred))
    y=gt.repeat(6,1,1,1)
    c=c.repeat(6,1,1)
    p=ros(p).repeat(6,1,1);r=r.repeat(6,1,1,1)
    ends=[9,10,15,16]
    limbs=ends+[7,8,13,14]
    torso=[5,6,11,12]
    base_p,base_r=runhead(net,x,c)
    rows=[];detail=[]
    for key,ids,fraction in [('raw',[],0),('hands',[9,10],1),('feet',[15,16],1),('half',ends,.5),('ends',ends,1),('arms',[7,8,9,10],1),('legs',[13,14,15,16],1),('limbs',limbs,1),('shoulder_axis',[5,6],1),('hip_axis',[11,12],1),('both_axes',torso,1),('spine',torso,1),('half_torso',torso,.5),('torso',torso,1),('everything_except_ends',[i for i in range(17) if i not in ends],1),('perfect',list(range(17)),1)]:
        t=x.clone()
        if ids:t[:,:,ids]=torch.lerp(x[:,:,ids],y[:,:,ids],fraction)
        if key in ['shoulder_axis','hip_axis','both_axes','spine']:
            for start in [5,11]:
                if start not in ids:continue
                sl=slice(start,start+2)
                offset=(y[:,:,sl]-x[:,:,sl]).mean(2,keepdim=True)
                # Orientation swaps preserve pair midpoint and fixed center.
                t[:,:,sl]=x[:,:,sl]+offset if key=='spine' else y[:,:,sl]-offset
        assert float(center(t).abs().max())<2e-6
        a,b=runhead(net,t,c)
        m=metrics(a,b,p,r)
        change=angle(b,base_r)
        e=angle(b,r)
        if key=='raw':change.zero_()
        yaw=euler(r)[...,2].cpu().numpy()
        span=np.ptp(np.rad2deg(np.unwrap(np.deg2rad(yaw),axis=1)),axis=1)
        for label,subset in [('yaw60',span>=60),('yaw30',span>=30),('small',span<30)]:
            if not subset.any():continue
            co=tensor(subset).bool()
            turnrows.append([tag,key,label,int(subset.sum()//6),float(e[co].mean()),float(m[co,3].mean()),float(change[co].mean()),float(change[co].quantile(.95)),float(change[co].max())])
        cols=[*m.mean(0).tolist(),float(e.quantile(.95)),float(change.mean()),float(change.quantile(.95)),float((a-base_p).abs().mean()*1000),float((normalize(a)-normalize(base_p)).abs().mean()),float(wrap(euler(b)-euler(base_r)).mean(0).mean(0)[2])]
        rows.append([tag,key,*cols])
        for i,v in enumerate(m.cpu().numpy()):
            detail.append([tag,key,SEEDS[i//64],(i//32)%2,jobs[i%32]['id'],i%32,v[0],v[3],v[4:7].mean(),v[7:10].mean(),v[10]])
        print(tag,key,'err',np.round([cols[0],cols[3],np.mean(cols[4:7]),np.mean(cols[7:10]),cols[10]],4),'shift',np.round(cols[-5:-2],3),flush=True)
    return rows,detail
if __name__=='__main__':
    torch.set_num_threads(3)
    turnrows=[]
    net=load_net('gap_transformer')
    zip_arrays=list(zip(*(inputs(c) for c in jobs)))
    rows=[];detail=[]
    for tag in sys.argv[1:] or ['warm']:
        a,b=analyze(tag);rows.extend(a);detail.extend(b)
    save('turns','method repair subset clips rot_deg yaw_deg change_deg change_p95 max_change',turnrows)
    save('propagation','method repair rot_deg roll_deg pitch_deg yaw_deg x_mm y_mm z_mm nx ny nz return_mae rot_p95 change_deg change_p95 change_mm change_norm change_yaw_deg',rows)
    save('propagation_clips','method repair seed variant vmd clip rot_deg yaw_deg position_mm norm_mae return_mae',detail)

