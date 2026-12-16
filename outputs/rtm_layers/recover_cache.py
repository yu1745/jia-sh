"""Cache E203 activations for a separately trained depth head and pose correction."""
import numpy as np, json,torch,sys,time,os
from refine import H,P,geometry,model
from train import ortho
R=H/'recovery';R.mkdir(exist_ok=True)
C=P/'recovery';C.mkdir(exist_ok=True)
JOBS=json.loads((H/'jobs.json').read_text())

def specs():
    for kind in ['full','crop','hard']:
        for i,c in enumerate(JOBS):
            if kind=='hard' and c['role']=='train':continue
            old=kind=='full' or (kind=='crop' and (c['role']!='train' or i%5==0))
            yield dict(i=i,id=c['id'],kind=kind,role=c['role'],folder=kind if old else 'lower')

def coords(z,box,score,fov,w=108,h=192,bottom=192):
    x=geometry(z,box,score,fov,w,h)
    px=(z[:,:,:2]-112)/224*box[:,None,2:]+box[:,None,:2]
    rays=(px-[w/2,h/2])*[1,-1]*np.tan(np.deg2rad(fov*.5))*2/h
    head=rays[:,:5].mean(1);pel=rays[:,11:13].mean(1);neck=rays[:,5:7].mean(1)
    # With a fixed camera, apparent scale and the foot-ground intersection both carry range cues.
    def dist(a,b):return np.linalg.norm(a-b,axis=-1)
    foot=-rays[:,15:,1].min(1)
    torso=dist(neck,pel);thigh=dist(rays[:,11:13],rays[:,13:15])
    calf=dist(rays[:,13:15],rays[:,15:17])
    legs=(thigh+calf).mean(1)
    scales=np.c_[foot,torso,thigh,calf,legs,torso+legs,dist(head,pel)+legs,
                  dist(head,pel),dist(head,neck),dist(rays[:,5],rays[:,6]),dist(rays[:,11],rays[:,12]),
                  rays[:,:,1].max(1)+foot,box[:,2]*np.tan(np.deg2rad(fov*.5))*2/h,
                  dist(rays[:,1],rays[:,2]),dist(rays[:,3],rays[:,4]),rays[:,:5,1].mean(1)]
    # No visibility labels or camera-to-subject distance are passed into the models.
    margin=(bottom-px[:,[0,5,6,11,12,13,14,15,16],1])/np.maximum(box[:,2:3],1.)
    return x,np.c_[scales,np.clip(margin*5,-2,2)].astype('f')

@torch.no_grad()
def project(net,x,z,v,sc):
    # Preserve the frozen E architecture, including its raw linear output and temporal latent.
    h=net.stem(x)
    f=net.proj(v.flatten(3).transpose(-1,-2))
    global_grid=f.unflatten(2,(4,2,3,2)).mean((3,5))
    delta=z[...,:2].unsqueeze(-2)*(6/224)-net.centres
    local=torch.softmax(delta.square().sum(-1)*(-.5/.72**2),dim=-1)@f
    a=h+net.mix(global_grid.flatten(2))+net.local(local.flatten(2))
    start=a
    for b,c in zip(net.blocks,net.conv):a=a+c(b(a).transpose(1,2)).transpose(1,2)
    y=net.head(a).float()
    e_y=torch.cat([(y[:,:,:3]-y[:,0:1,:3])*.20,y[:,:,3:]],-1)
    length=sc[:,:,:18].clamp(.004,1.2)
    logrel=(length.log()-length.log().median(1,keepdim=True).values).clamp(-.65,.65)
    rel=sc[:,:,:18]-sc[:,:,:18].median(1,keepdim=True).values
    geo=torch.cat([sc[:,:,:18]*4,sc[:,:,18:],logrel*6,(rel*36).clamp(-4,4)],-1)
    out=torch.cat([e_y,geo,x,net.head[0](a).float(),start.float(),global_grid.flatten(2).float(),local.flatten(2).float()],-1)
    return out

def cache():
    items=list(specs());(R/'meta.json').write_text(json.dumps(items))
    net=model('E',203)
    for kind in ('full','crop','hard'):
        seq=[r for r in items if r['kind']==kind]
        dst=C/f'{kind}.npy'
        if dst.exists():continue
        start=time.time()
        for b in range(0,len(seq),24):
            rows=[]
            for r in seq[b:b+24]:
                i=r['i'];src=P/r['folder']/f'{i}.npz'
                limit=time.time()+300
                while not src.exists() and time.time()<limit:time.sleep(1)
                with np.load(src) as f:
                    z=f['z'];box=f['crops'];score=f['score']
                    bottom=int(f['height']) if 'height' in f else (192 if kind=='full' else (117,132,147)[(i//5)%3])
                    x,s=coords(z,box,score,JOBS[i]['fov'],bottom=bottom)
                    rows.append((x,z,f['D'],s))
            args=[torch.from_numpy(np.stack(a)).cuda() for a in zip(*rows)]
            with torch.autocast('cuda',dtype=torch.bfloat16):a=project(net,*args)
            arr=a.float().cpu().numpy()
            if b==0:out=np.lib.format.open_memmap(C/'build.npy',mode='w+',dtype='f',shape=(len(seq),*arr.shape[1:]))
            assert np.isfinite(arr).all()
            out[b:b+len(arr)]=arr
            if b%480==0:print(kind,b,arr.shape,round(time.time()-start,1),flush=True)
        out.flush();del out
        os.replace(C/'build.npy',dst)
        print(kind,len(seq),'done',flush=True)
if __name__=='__main__':cache()
