"""Only mine candidates on the existing training split. No clipping at 8 s boundaries."""
from score import *
from scipy.ndimage import uniform_filter1d
from collections import defaultdict

def candidates(k,r,j):
    x=r['strength']
    t=len(x)
    if t<180:return {}
    h=j[:,11:13].mean(1)
    # Avoid cuts, single-frame spikes, and unbounded travel in the preview.
    displacement=norm(np.diff(j[:,5:],axis=0)).max(1)
    clean=maximum_filter1d(np.r_[0,displacement],181)<.19
    clean[:90]=False
    clean[t-90:]=False
    side=np.cos(np.radians(r['heading']))
    avg=lambda a,n:uniform_filter1d(a.astype(float),n,mode='nearest')
    span=lambda a:maximum_filter1d(a,37,axis=0)-minimum_filter1d(a,37,axis=0)
    steady=1-smoothstep(norm(span(h)[:,[0,2]]),.045,.22)
    still=1-smoothstep(norm(span(j[:,15:17])).max(1),.065,.24)
    visible=smoothstep(avg(side,27),.25,.95)
    out={}
    for i,name in enumerate(r['names']):
        a=x[:,i]
        strength=avg(abs(a),7)
        other=np.max(np.delete(abs(x),i,axis=1),axis=1)
        rank=strength*(1-.5*avg(other,15))
        if name!='turn':rank*=.25+.75*visible
        if name=='chest_side':
            # Require a nearby opposite peak and reward a quiet pelvis.
            opp=np.where(a>=0,maximum_filter1d(-a,37),maximum_filter1d(a,37))
            rank*=np.clip(opp,0,1)*steady*still
        if name=='side_reach':rank*=.3+.7*steady
        if name=='hip_side':rank*=still
        if name=='bend':rank*=1-smoothstep(abs(r['cues'][:,1]),72,95)
        if name=='jump_side':rank=strength*(.4+.6*visible)
        if name=='turn':
            rank*=smoothstep(maximum_filter1d(side,91)-minimum_filter1d(side,91),.9,1.9)
        rank=np.where(clean,rank,0)
        f=int(rank.argmax())
        if rank[f]>.04:out[str(name)]=dict(id=k,frame=f,rank=round(float(rank[f]),5),value=round(float(a[f]),4))
    return out

def main():
    cfg=config()
    pool=defaultdict(list)
    rows=[]
    for row in json.loads((W/'attributes_v1/index.json').read_text()):
        if row['role']!='train':continue
        k=row['id']
        j=source(k)
        r=score(j,cfg)
        for name,c in candidates(k,r,j).items():pool[name].append(c)
        counts=(abs(r['strength'])>=.4).sum(0)
        rows.append([k,len(j),*counts])
        if len(rows)%200==0:print(len(rows),flush=True)
    with (H/'coverage.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['id','frames',*cfg['rules']])
        writer.writerows(rows)
    top={n:sorted(v,key=lambda c:-c['rank'])[:12] for n,v in pool.items()}
    (H/'candidates.json').write_text(json.dumps(top,indent=2))
    print(len(rows),np.sum(np.array(rows)[:,1:],axis=0))
    print({k:v[0] for k,v in top.items()})
if __name__=='__main__':main()
