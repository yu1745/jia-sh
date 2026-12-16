"""Cross-ID near-copy screen and matched alternate back views. No validation labels used."""
from mine import *
from clean import cfg
def motion(c):
    f=c['start']
    x=np.memmap(W/f"sixh/motion/{c['id']}.bin",'f','r').reshape(-1,17,3)[f:f+240,5:]
    return x-x[:,6:8].mean(1,keepdims=True)
def dedup(cs):
    original=np.load(W/'semantic_v4/labels.npz')['source_rows']
    prev=[jobs[i] for i in original]
    a=np.stack(list(map(motion,prev+cs)))
    # Probe 3-second subsegments against earlier clips, refine candidates to frame precision.
    blocks=np.stack([a[:,k:k+90:9] for k in range(0,151,15)],1)
    x=blocks.reshape(-1,360)
    x=x-x.reshape(-1,10,36).mean(1)[:,None].repeat(10,axis=1).reshape(x.shape)
    x/=np.linalg.norm(x,axis=1,keepdims=True).clip(.01)
    n=len(prev);matches=[];keep=[]
    for i in range(0,len(cs),32):
        sim=(x[(n+i)*11:(n+i+32)*11]@x.T).reshape(-1,11,len(a),11)
        for k,m in enumerate(sim):
            p=n+i+k
            for q in np.flatnonzero(m[:,:p].max((0,2))>.93):
                u,v=np.unravel_index(m[:,q].argmax(),(11,11))
                lag=(u-v)*15
                best=10.
                for d in range(lag-8,lag+9):
                    if abs(d)>90:continue
                    delta=a[p,max(0,d):min(240,240+d)]-a[q,max(0,-d):min(240,240-d)]
                    best=min(best,float(np.sqrt((delta**2).sum(-1).mean())))
                if best<.035:
                    matches.append(dict(index=i+k,reference=int(q-n),rms=best))
                    break
            else:keep.append(i+k)
    (H/'excluded.json').write_text(json.dumps(matches,indent=2))
    print('near copies',len(matches),'original matches',sum(v['reference']<0 for v in matches))
    return np.array(keep)
def run():
    cs=json.loads((H/'recipes.json').read_text())
    ex=np.load(P/'extra.npz');j=ex['j'];y=ex['labels']
    keep=dedup(cs);np.save(P/'keep.npy',keep)
    print('kept',len(keep),(abs(y[keep][:,:,[13,7]])>=.35).sum((0,1)))
    out=[];labels=[];idx=[]
    for i in keep:
        c=cs[i].copy()
        h=np.arctan2(y[i,:,32],y[i,:,33])
        g=(abs(y[i,:,13])>=.35)&(abs(h)<np.pi/4)
        if min((g&(y[i,:,13]>0)).sum(),(g&(y[i,:,13]<0)).sum())<6:continue
        # Rotate the camera around the origin. Recenter, check all projected joints.
        c.update(theta=c['theta']+np.pi,offset=-c['offset'],index=len(out),seed=16000000+len(out))
        if checks(j[i],c)['flags']:continue
        label=y[i].copy();label[:,32:34]*=-1;label[:,34:36]*=-1;label[:,39]-=180
        out.append(c);labels.append(label);idx.append(i)
        if len(out)==80:break
    print('back',len(out),np.sum(abs(np.stack(labels)[:,:,13])>=.35))
    (H/'back.json').write_text(json.dumps(out,indent=1))
    np.savez(P/'back.npz',labels=np.stack(labels),source=idx,ids=ex['ids'][idx])
if __name__=='__main__':run()
