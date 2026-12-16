"""Sample extra fixed cameras from train only. Construct a disjoint oblique camera test."""
from mine import *
from isolation import mix

def rotate(y,delta):
    z=y.copy()
    yaw=np.arctan2(y[:,32],y[:,33])-delta
    s,c=np.sin(yaw),np.cos(yaw)
    z[:,32:34]=np.stack([s,c],1)
    f,l=(y[:,:32]@mix)[:,:2].T
    # Rotate before clamping. A clipped x/y pair cannot be rotated losslessly.
    z[:,34:36]=np.clip(np.stack([f*c-l*s,f*s+l*c],1),-1,1)
    z[:,39]-=np.degrees(delta)
    return z
def frame(c,j,angle):
    co,si=np.cos(angle),np.sin(angle)
    u=j[:,:,0]*co-j[:,:,2]*si
    d=c['distance']-j[:,:,0]*si-j[:,:,2]*co
    if d.min()<.8:return None
    center=float((u.min()+u.max())*.5)
    scale=max(((abs(u-center)+.12)/d).max()*16/9,((abs(j[:,:,1]-c['height'])+.16)/d).max())
    return dict(c,offset=center,theta=float(angle),fov=max(c['fov'],float(np.degrees(2*np.arctan(1.05*scale)))))
def write(rows,tag):
    cameras,y,ix=zip(*rows)
    for i,c in enumerate(cameras):c['index']=i
    np.savez(P/f'{tag}.npz',labels=np.stack(y),ids=[c['id'] for c in cameras],source=ix)
    (H/f'{tag}.json').write_text(json.dumps(cameras,indent=1))
    print(tag,len(y),len(set(ix)),np.histogram([np.degrees(c['theta'])%360 for c in cameras],np.linspace(0,360,13))[0])
def main():
    rng=np.random.default_rng(10838)
    ex=np.load(P/'extra.npz');keep=np.load(P/'keep.npy')
    cs=json.loads((H/'recipes.json').read_text())
    y=ex['labels'];j=ex['j']
    label=np.load(W/'semantic_v4/labels.npz')
    dev=int(label['dev_end'])
    assert not set(ex['ids'])&set(label['ids'][int(label['train_end']):])
    # Require co-rotation plus a large actual change; isolated hip motion is not a full turn.
    turn=(abs(y[:,:,10])>=.35).sum(1)
    change=abs((y[:,30:,39]-y[:,:-30,39]+180)%360-180)
    score=turn+0.25*(change>=75).sum(1)
    rank=keep[np.argsort(-score[keep])]
    remaining=rng.permutation(rank[48:])
    rows=[]
    for r,i in enumerate(np.r_[rank[:48],remaining]):
        count=3 if r<48 else 1
        phi=rng.uniform(-np.pi,np.pi)
        group=[]
        for k in range(count):
            angle=phi+(k*2*np.pi/count)+rng.uniform(-.24,.24)
            angle=(angle+np.pi)%(2*np.pi)-np.pi
            c=frame(cs[i],j[i],angle)
            if not c or checks(j[i],c)['flags']:continue
            group.append((c,rotate(y[i],angle-cs[i]['theta']),i))
        rows.extend(group[:192-len(rows)])
        if len(rows)>=192:break
    print('turn frames original vs sampled',turn[keep].mean(),np.mean([turn[i] for _,_,i in rows]))
    write(rows,'azimuth')
    rows=[]
    rng=np.random.default_rng(52276)
    for i,idx in enumerate(label['source_rows'][dev:dev+65]):
        c=jobs[idx];z=label['labels'][dev+i]
        with np.load(W/f'semantic_v4/rig/{idx}.npz') as obj:
            o=int(obj['offset']);s=obj['j'][o:o+240]
        delta=np.radians(45+90*(i%4)+rng.uniform(-12,12))
        v=frame(c,s,c['theta']+delta)
        assert v is not None
        v.update(wear=c.get('actual',c['wear']),seed=9800000+int(label['idx'][dev+i]))
        rows.append((v,rotate(z,delta),i))
    write(rows,'oblique')
if __name__=='__main__':main()
