from metrics import *
from train_motion import targets,load,local,torch
def diagnostics():
    # Resolve which error comes from compression and which from the visual input.
    byclip=np.stack([targets(c)[0] for c in jobs])
    j=local(torch.tensor(byclip,dtype=torch.float32,device='cuda'))
    gt=j[16:48]
    codec=load('joint','cuda').requires_grad_(False)
    z=codec.encode(gt.reshape(32,25,204))
    rec=local(codec.decode(z).reshape_as(gt))
    avg=j[48:].mean((0,1))
    print('teacher',float((gt-rec).norm(dim=-1).mean()*1000),'mean pose',float((gt-avg).norm(dim=-1).mean()*1000))
    rows=[]
    for group in ['plain','lift','warm']:
        for seed in [551,907,177]:
            path=H/f'{group}{seed}.npz'
            if not path.exists():continue
            d=np.load(path)
            a,b=d['pred'],d['gt']
            assert np.max(abs(b-gt.cpu().numpy()))<1e-5
            dist=norm(a-b)
            swaps=[]
            for l,r in [(9,10),(15,16)]:
                direct=dist[:,:,l]+dist[:,:,r]
                swap=norm(a[:,:,l]-b[:,:,r])+norm(a[:,:,r]-b[:,:,l])
                swaps.append(float((swap<direct).mean()))
            # Direct token space retrieval between predicted windows and true windows.
            zhat=torch.tensor(d['tokens'],device='cuda')
            e=torch.cdist(zhat.flatten(1),z.flatten(1))
            ranks=1+(e<e.diag()[:,None]).sum(1)
            rows.append([group,seed,float((ranks<=1).float().mean()),float((ranks<=5).float().mean()),*swaps])
        if any(r[0]==group for r in rows):print(group,np.mean([r[2:] for r in rows if r[0]==group],0))
    with open(H/'diagnostic.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow('method seed match1 match5 hand_pair_swap_closer foot_pair_swap_closer'.split());w.writerows(rows)
if __name__=='__main__':diagnostics()
