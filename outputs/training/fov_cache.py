from fixed_fov import *
import concurrent.futures
def prepare(src):
    job_spec=json.loads(src.read_text())
    u=np.array(job_spec['gt']);bottom=job_spec['bottom']
    f=job_spec['f'];k=job_spec['k'];angle=job_spec['theta']
    frames=f+np.arange(25)*4
    p,A=target(k,frames,angle)
    assert np.max(abs(p[:,2]-(u[:,-1]-u[0,-1])/.105))<.001
    xy,visible=project(u,bottom)
    def frame(i):
        return job((cv2.imread(str(src.with_name(src.stem+f'_{i}.jpg'))),bottom))
    items=list(pool.map(frame,range(25)))
    z=np.zeros((25,17,3),np.float32);b=np.zeros((25,3));v=np.zeros((25,16,384),np.float16);scores=np.zeros(25)
    rgb=[];idx=[]
    for i,x in enumerate(items):
        if x is None:continue
        scores[i],c,z[i],image=x
        b[i]=(np.asarray(c)+[144,bottom-320,0])/768
        rgb.append(image);idx.append(i)
    return dict(z=z,box=b,v=v,scores=scores,visible=visible,xy=xy,xyz=p,R=A,frames=frames,sensor=[144,bottom-320,480,320],truth=u,bottom=bottom),idx,rgb
if __name__=='__main__':
    base=W/'fovtrain'
    sources=[base/f'{k}_{j}.json' for k in (1,3,4,5,6,7,8,9,10) for j in range(8)]
    sources=[p for p in sources if not p.with_suffix('.npz').exists()]
    start=time.perf_counter()
    with ThreadPoolExecutor(6) as pool,ThreadPoolExecutor(1) as prefetch:
        for i,path in enumerate(sources):
            if i==0:future=prefetch.submit(prepare,path)
            d,idx,images=future.result()
            if i+1<len(sources):future=prefetch.submit(prepare,sources[i+1])
            if idx:d['v'][idx]=encode(np.stack(images))
            np.savez(path.with_suffix('.part.npz'),**d)
            os.replace(path.with_suffix('.part.npz'),path.with_suffix('.npz'))
            if (i+1)%8==0:print(i+1,round((i+1)*25/(time.perf_counter()-start),1),flush=True)
