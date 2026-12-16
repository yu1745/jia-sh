"""Evaluate saved predictions. No training or inference data are changed here."""
from run import *
def write(file,keys,rows):
    with (ROOT/(file+'.csv')).open('w',newline='') as h:
        w=csv.writer(h);w.writerow(keys.split());w.writerows(rows)
@torch.no_grad()
def main():
    torch.set_num_threads(2)
    seeds=[551,907,177]
    if 'partial' in sys.argv:
        seeds=[s for s in seeds if all((ROOT/f'{m}{s}.csv').exists() for m in 'ABCD')]
    assert seeds
    clips=jobs[16:48]
    assert set(c['id'] for c in clips)=={12,15}
    assert not set(c['id'] for c in jobs[48:]) & {11,12,15}
    _,p,r=zip(*(ev.inputs(c) for c in clips))
    p=ev.ros(torch.tensor(np.stack(p),dtype=torch.float32));r=torch.tensor(np.stack(r),dtype=torch.float32)
    peak=p.abs().amax(1)
    y=ev.normalize(p)
    turns=np.ptp(np.unwrap(ev.euler(r)[:,:,2].numpy(),period=360,axis=1),axis=1)>=60
    active=peak[:,0].numpy()>=.05
    y=y.repeat(2,1,1);r=r.repeat(2,1,1,1)
    ids=np.array([c['id'] for c in clips])
    cols='rot roll pitch yaw depth horizontal vertical xyz above45_pct depth_delta depth_abs depth_sign_pct'
    details=[];groups=[];overall=[];paired=[];tracks={};selection=[]
    for mode in 'ABCD':
        aa=[];angles=[]
        for seed in seeds:
            path=ROOT/f'{mode}{seed}'
            state=torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True)
            log=list(csv.DictReader(path.with_suffix('.csv').open()))
            assert int(min(log,key=lambda v:float(v['score']))['step'])==state['step']
            selection.append([mode,seed,state['params'],state['step'],min(float(v['score']) for v in log),float(log[-1]['loss'])])
            with np.load(path.with_suffix('.npz')) as file:
                q,b=map(torch.from_numpy,[file['p'],file['r']])
            assert q.shape==y.shape and b.shape==r.shape and q[:,0].abs().max()<1.e-6 and q.abs().max()<=1.00001
            assert (torch.linalg.det(b)-1).abs().max()<.001
            z=metrics(q,b,y,r)
            e=ev.angle(b,r)
            valid=y[:,:,0].abs()>.2
            sign=((q[:,:,0]*y[:,:,0]>0)&valid).sum(1)/valid.sum(1).clamp_min(1)*100
            v=torch.column_stack((z,(q-y)[:,:,0].diff(dim=1).abs().mean(1),q[:,:,0].abs().mean(1),sign)).numpy()
            assert np.isfinite(v).all()
            aa.append(v);angles.append(e.numpy())
            for i,t in enumerate(v): details.append([mode,seed,i//32,i%32,ids[i%32],int(turns[i%32]),peak[i%32,0].item(),*t])
            groups.append([mode,str(seed),*v.mean(0),v[np.tile(active,2),4].mean(),v[np.tile(~active,2),4].mean()])
        a=np.array(aa);tracks[mode]=a
        overall.append([mode,state['params'],*a.mean((0,1)),a[:,np.tile(active,2),4].mean(),a[:,np.tile(~active,2),4].mean(),np.percentile(angles,95)])
        print(mode,np.round(overall[-1][1:],4))
        for key,mask in [('vmd12',ids==12),('vmd15',ids==15),('turn',turns),('orig',np.arange(64)<32),('alt',np.arange(64)>=32)]:
            if len(mask)==32:mask=np.tile(mask,2)
            groups.append([mode,key,*a[:,mask].mean((0,1)),a[:,mask&np.tile(active,2),4].mean(),a[:,mask&np.tile(~active,2),4].mean()])
    for base,new in ['AB','AC','AD','CD']:
        d=(tracks[new]-tracks[base]).reshape(len(seeds),2,32,-1).mean(1)
        for name,k,mask in [('rot',0,ids>0),('yaw',3,ids>0),('depth',4,ids>0),('xyz',7,ids>0),('active_depth',4,active),('small_depth',4,~active)]:
            vals=d[:,mask,k]
            paired.append([base,new,name,vals.mean(),*vals.mean(1),(vals.mean(0)<0).sum(),mask.sum()])
    prefix='partial_' if 'partial' in sys.argv else ''
    write(prefix+'summary','model params '+cols+' active_depth small_depth p95_rot',overall)
    write(prefix+'groups','model subset '+cols+' active_depth small_depth',groups)
    write(prefix+'windows','model seed view window vmd turn depth_peak_m '+cols,details)
    write(prefix+'selection','model seed params step val_score final_batch_loss',selection)
    write(prefix+'paired','base model metric delta '+' '.join('seed'+str(i) for i in seeds)+' improved_windows total_windows',paired)
if __name__=='__main__':main()
