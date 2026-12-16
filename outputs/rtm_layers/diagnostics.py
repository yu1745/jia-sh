"""Frozen-weight feature alignment and torso confidence diagnostics, without fitting a gate."""
from train import H,P,geometry,torch,np,Layer,predictions,json
from evaluate import save,masks,measures

def read():
    manifest=json.loads((H/'meta.json').read_text())
    jobs=json.loads((H/'jobs.json').read_text())
    test=[];conf=[];dev=[];x=[];v=[]
    for r in manifest:
        if r['role']=='train':continue
        i=r['i']
        with np.load(P/('crop' if r['crop'] else 'full')/f'{i}.npz') as d:
            z=d['z']
            q=z[:,[5,6,11,12],2].mean(1)
            if r['role']=='dev':
                dev.extend(q)
                continue
            test.append(r);conf.append(q)
            x.append(geometry(z,d['crops'],d['score'],jobs[i]['fov']))
            v.append(d['D'])
    return test,np.stack(conf),np.percentile(dev,25),torch.tensor(np.stack(x)),torch.from_numpy(np.stack(v))

@torch.no_grad()
def main():
    meta,q,cut,x,v=read();print('dev q25',cut)
    truth=np.load(P/'truth.npy')[[c['i'] for c in meta]]
    groups=masks(truth,meta)
    rows=[];align=[]
    for seed in [203,517,941]:
        for mode in 'AD':
            p=np.load(H/f'{mode}{seed}.npy')
            stats=measures(p,truth)
            for name in ['full','crop','side','bend']:
                for quality,m in [('low',q<cut),('high',q>=cut)]:
                    flag=m&groups[name]
                    rows.append(dict(group=name,model=mode,seed=seed,quality=quality,threshold=cut,n=flag.sum(),
                                     rot=stats['rot'][flag].mean(),yaw=stats['yaw'][flag].mean(),depth=stats['depth'][flag].mean()))
        # Preserve joint coordinates, feature distribution, and weights.
        # Only the match between the spatial tensor and frame time is broken.
        ck=torch.load(H/f'D{seed}.pt',map_location='cpu',weights_only=True)
        net=Layer('D',ck['dim']);net.load_state_dict(ck['state']);net.cuda().eval()
        out=[]
        for a,b in zip(x.split(24),v.split(24)):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(a.cuda(),torch.roll(b.cuda(),12,dims=1))
            out.append(predictions(pred).cpu().numpy())
        shifted=measures(np.concatenate(out),truth)
        for name,m in groups.items():
            align.append(dict(seed=seed,group=name,rot=stats['rot'][m].mean(),shift_rot=shifted['rot'][m].mean(),
                              depth=stats['depth'][m].mean(),shift_depth=shifted['depth'][m].mean()))
    save('confidence.csv',rows);save('shift.csv',align)
    for group in ('full','crop','side','bend'):
        for qual in ('low','high'):
            a=[r for r in rows if r['group']==group and r['quality']==qual]
            print(group,qual,a[0]['n'],np.mean([r['rot'] for r in a if r['model']=='A']),np.mean([r['rot'] for r in a if r['model']=='D']))
        print('shift',np.mean([r['shift_rot'] for r in align if r['group']==group]))
if __name__=='__main__':main()
