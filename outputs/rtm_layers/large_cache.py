"""Decode cached VMD renders, run detection and feature extraction, checkpoint every 200 windows."""
from large_plan import L,D,S,P,json,np,sys,time,H
from large_gpu import GPU,torch
from recover_cache import coords,project,model
sys.path.insert(0,str(H.parent/'sixh'))
import packed,os,concurrent.futures as cf
plan=json.loads((L/'plan.json').read_text())
N=200
def decode(part):
    images=np.empty((len(part),25,192,108,3),'u1')
    buf=np.empty((25,192,112,12),'u1')
    last=None
    for b,c in enumerate(part):
        key=(c['part'],c['shard'])
        if key!=last:
            file=S/f"packed/{key[0]}{key[1]:03}.lz4"
            offsets=np.fromfile(file,dtype='<i8',count=101)
            last=key
        a,e=offsets[c['j']:c['j']+2]
        raw=np.fromfile(file,'u1',count=e-a,offset=a)
        packed.decode(raw,buf)
        images[b]=buf[:,:,2:-2,:3]
    return images

@torch.inference_mode()
def cache():
    gpu=GPU();encoder=model('E',203)
    def batch(images,records):
        blocks=[]
        for im in images:
            z,b,s,v=gpu.run(im)
            blocks.append((z,b,s,v.half()))
        z,b,s,v=[torch.stack(q) for q in zip(*blocks)]
        zz,bb,ss=[a.cpu().numpy() for a in (z,b,s)]
        geom=[coords(zz[i],bb[i],ss[i],r['fov'],bottom=im.shape[1]) for i,(r,im) in enumerate(zip(records,images))]
        x,sc=[torch.as_tensor(np.stack(a),device='cuda') for a in zip(*geom)]
        with torch.autocast('cuda',dtype=torch.bfloat16):feat=project(encoder,x,z,v,sc)
        a=feat.cpu().numpy()
        if not np.isfinite(a).all():raise ValueError('bad features')
        return a,zz,bb,ss
    start=time.time()
    todo=[i for i in range(0,len(plan),N) if not (D/f'b{i}.npz').exists()]
    if not todo:return
    with cf.ThreadPoolExecutor(1) as pool:
        future=pool.submit(decode,plan[todo[0]:todo[0]+N])
        for n,i in enumerate(todo):
            ims=future.result()
            if n+1<len(todo):future=pool.submit(decode,plan[todo[n+1]:todo[n+1]+N])
            records=plan[i:i+N];features=[];counts=[];crops=[];sub=[];cutids=[];heights=[]
            for j in range(0,len(ims),20):
                feat,z,b,s=batch(ims[j:j+20],records[j:j+20])
                features.append(feat);counts.extend((s>.3).sum(1))
                for u in range(len(feat)):
                    r=records[j+u]
                    if r['low']:continue
                    y=(z[u,:,13:15,1]-112)/224*b[u,:,2:]+b[u,:,1:2]
                    h=int(np.ceil(max(r['knee'],float(y.max()))))+int(np.random.default_rng(i+j+u+413).integers(6,17))
                    if h>186:continue
                    assert h>0 and h-r['knee']>=5.99 and h-y.max()>=5.99
                    crops.append(ims[j+u,:,:h].copy());sub.append(r);cutids.append(i+j+u);heights.append(h)
            cropfeat=[batch(crops[j:j+20],sub[j:j+20])[0] for j in range(0,len(crops),20)]
            f=np.concatenate(features);cftr=np.concatenate(cropfeat) if crops else f[:0]
            with (D/'block.tmp').open('wb') as out:
                np.savez(out,x=f,det=counts,crop=cftr,idx=np.asarray(cutids,'i'),height=heights)
            os.replace(D/'block.tmp',D/f'b{i}.npz')
            print(i+len(ims),'/',len(plan),'extra crops',len(crops),'det',round(np.mean(counts)/25,4),'elapsed',round(time.time()-start,1),flush=True)
if __name__=='__main__':cache()
