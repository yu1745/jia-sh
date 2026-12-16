"""Fixed virtual sensor on a larger render. Preserve every timestamp and out-of-view labels."""
import numpy as np, time,json,csv,os,torch
from concurrent.futures import ThreadPoolExecutor
from stress import extract,encode,HERE,W,cv2,net,nets,combine,depth,infer,correct,target,refine,six
from pathlib import Path
bounds=[560,507,462,436,410]
folder=W/'fixedfov'
folder.mkdir(exist_ok=True)
def sensor(img,bottom,width=480,height=320):
    return np.ascontiguousarray(img[bottom-height:bottom,384-width//2:384+width//2])
def project(u,bottom):
    xy=u[:,:34].reshape(-1,17,2)*768-[144,bottom-320]
    return xy,((xy>=0)&(xy<[480,320])).all(2)
def job(pair):
    img,bottom=pair
    return extract(sensor(img,bottom))
def build(f,side,pool):
    raw=W/f'test15/{f}_{side}'
    u=np.array(json.loads(raw.with_suffix('.json').read_text()))
    imgs=[cv2.imread(str(raw)+f'_{i}.jpg') for i in range(f,f+180)]
    assert all(im is not None for im in imgs)
    p,A=target(15,np.arange(f,f+180),side*np.pi/2)
    for bottom in bounds:
        path=folder/f'{f}_{side}_{bottom}.npz'
        if path.exists():continue
        xy,visible=project(u,bottom)
        t=time.perf_counter()
        z=np.zeros((180,17,3),np.float32);b=np.zeros((180,3));v=np.zeros((180,16,384),np.float16);scores=np.zeros(180)
        pending=[];ix=[]
        for i,item in enumerate(pool.map(job,[(im,bottom) for im in imgs])):
            if item is not None:
                scores[i],c,z[i],rgb=item
                # Back-project sensor coordinates using the known constant intrinsics.
                b[i]=(np.asarray(c)+[144,bottom-320,0])/768
                pending.append(rgb);ix.append(i)
            if len(ix)==16 or (i==179 and ix):
                v[ix]=encode(np.stack(pending));pending=[];ix=[]
        tmp=path.with_suffix('.part.npz')
        np.savez(tmp,z=z,box=b,v=v,scores=scores,visible=visible,xy=xy,xyz=p,R=A,frames=np.arange(f,f+180),sensor=[144,bottom-320,480,320])
        os.replace(tmp,path)
        print(path.name,'fps',round(180/(time.perf_counter()-t),2),'seen',sum(scores>0),flush=True)
def evaluate(path):
    d=np.load(path);f,side,bottom=map(int,path.stem.split('_'))
    z=d['z'];box=d['box'];vis=d['visible'];scores=d['scores'];ok=scores>0;truth=six(d['xyz'],d['R'])
    result=np.full_like(truth,np.nan);rot=np.full(len(z),np.nan);delta=np.full_like(result,np.nan)
    anchors=0
    for i,j in np.flatnonzero(np.diff(np.r_[False,ok,False])).reshape(-1,2):
        if j-i<17:continue
        s=slice(i,j);v=d['v'][s]
        _,R=infer(net,z[s],box[s],v);R,_=refine(R)
        p,_=combine(nets,z[s],box[s])
        x,q,sel=correct(z[s],box[s],-depth(z[s],box[s],v),scores[s])
        anchors+=len(sel);p[:,2]=-x
        result[s]=six(p,R)
        delta[s]=result[s]-truth[s];delta[s,:3]+=truth[i,:3]
        delta[s,3:]=(delta[s,3:]+180)%360-180
        rot[s]=np.rad2deg(np.arccos(np.clip(((R*d['R'][s]).sum((1,2))-1)/2,-1,1)))
    np.savez(folder/(path.stem+'.eval.npz'),truth=truth,pred=result,rot=rot,delta=delta)
    return [f,side,bottom,len(z),ok.sum(),np.isfinite(rot).sum(),*vis[:,[11,12,13,14,15,16]].reshape(-1,3,2).mean((0,2)),(~vis.any(1)).sum(),vis.all(1).sum(),anchors,*np.nanmean(abs(delta),axis=0),np.nanmean(rot)]
if __name__=='__main__':
    with ThreadPoolExecutor(6) as pool:
        for f,side in [(1500,0),(1500,1),(300,0)]:build(f,side,pool)
    rows=[evaluate(p) for p in sorted(folder.glob('*.npz')) if p.name.count('.')==1]
    with open(HERE/'fixed_fov.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow('start side bottom frames detected predicted hip_visible knee_visible ankle_visible no_landmarks all_landmarks anchors x y z roll pitch yaw rotation'.split());w.writerows(rows)
    for b in bounds:print(b,np.mean([r[3:] for r in rows if r[2]==b],0).round(3))
