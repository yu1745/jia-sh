"""Extract only full-height views. Low poses are never cropped."""
from large_gpu import GPU,torch
from recover_cache import project,coords,model,np,H,P,json,time,os
B=P/'hard';L=H/'hard'
block=200
@torch.inference_mode()
def run(B=B,L=L):
    plan=json.loads((L/'plan.json').read_text())
    gpu=GPU();enc=model('E',203)
    start=time.time()
    for lo in range(0,len(plan),block):
        dst=B/f'f{lo}.npz'
        if dst.exists():continue
        idx=[]
        for i in range(lo,min(lo+block,len(plan))):
            path=B/f'rgb/{i}.npy';deadline=time.time()+180
            while not path.exists() and not path.with_suffix('.skip').exists():
                if time.time()>deadline:raise RuntimeError('missing render '+str(i))
                time.sleep(.2)
            if path.exists():idx.append(i)
        values=[];counts=[]
        for j in range(0,len(idx),20):
            take=idx[j:j+20];tmp=[]
            for i in take:
                z,b,s,v=gpu.run(np.load(B/f'rgb/{i}.npy'))
                tmp.append((z,b,s,v.half()))
            z,b,s,v=[torch.stack(q) for q in zip(*tmp)]
            zz,bb,ss=[a.cpu().numpy() for a in (z,b,s)]
            geo=[coords(zz[k],bb[k],ss[k],plan[i]['fov']) for k,i in enumerate(take)]
            x,sc=[torch.as_tensor(np.stack(a),device='cuda') for a in zip(*geo)]
            with torch.autocast('cuda',dtype=torch.bfloat16):feat=project(enc,x,z,v,sc)
            values.append(feat.cpu().numpy())
            counts.extend((ss>.30).sum(1))
        a=np.concatenate(values)
        assert np.isfinite(a).all()
        with (B/'tmp.npz').open('wb') as f:np.savez(f,x=a,ids=idx,counts=counts)
        os.replace(B/'tmp.npz',dst)
        print(lo+len(idx),len(idx),round(np.mean(counts)/25,4),round(time.time()-start,1),flush=True)
if __name__=='__main__':run()
