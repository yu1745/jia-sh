"""Cache only full renders and permitted crops of those renders."""
from knee_data import jobs,cuts,A,B,P,np,json,time
from recover_cache import model,coords,project,torch,C
import os
@torch.inference_mode()
def build():
    records=cuts()
    full=np.load(C/'full.npy',mmap_mode='r')
    assert full.shape==(len(jobs),25,1170)
    net=model('E',203)
    tmp=B/'writing.npy'
    dest=np.lib.format.open_memmap(tmp,mode='w+',dtype='f',shape=(len(records),25,1170))
    for k in range(0,len(records),20):
        rows=[]
        for r in records[k:k+20]:
            i=r['i'];src=B/f'{i}.npz'
            until=time.time()+240
            while not src.exists() and time.time()<until:time.sleep(.4)
            with np.load(src) as f:
                assert int(f['height'])==r['bottom']
                z=f['z'];x,s=coords(z,f['crops'],f['score'],jobs[i]['fov'],bottom=r['bottom'])
                rows.append((x,z,f['D'],s))
        args=[torch.from_numpy(np.stack(a)).cuda() for a in zip(*rows)]
        with torch.autocast('cuda',dtype=torch.bfloat16):a=project(net,*args)
        dest[k:k+len(rows)]=a.float().cpu().numpy()
        if k%200==0:print('features',k,flush=True)
    assert np.isfinite(dest).all()
    dest.flush();del dest
    (B/'strict_ids.json').write_text(json.dumps([r['i'] for r in records]))
    os.replace(tmp,B/'strict.npy')
if __name__=='__main__':build()
