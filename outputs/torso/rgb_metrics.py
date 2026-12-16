from direct import *
@torch.no_grad()
def main():
    torch.set_num_threads(3)
    net=ev.load_net('gap_transformer')
    c,y,R=labels(jobs[16:48])
    turns=np.ptp(np.unwrap(ev.euler(R)[:,:,2].cpu().numpy(),period=360,axis=1),axis=1)>=60
    c,y,R=c.repeat(2,1,1),ev.normalize(y).repeat(2,1,1),R.repeat(2,1,1,1)
    cols='rot roll pitch yaw nx ny nz norm above45_pct p95 return_mae'
    groups=[];rows=[]
    for mode in ['static','control','axis','direct']+sys.argv[1:]:
        for seed in [551,907,177]:
            if mode=='static':
                p=torch.zeros_like(y)
                r=torch.eye(3,device=y.device).expand_as(R)
            elif mode in ['direct','aux']:
                a=np.load(H/f'{mode}{seed}.npz')
                p,r=map(ev.tensor,(a['p'],a['r']))
            else:
                a=np.load(H/f'{mode}{seed}six.npz')
                x=ev.tensor(np.concatenate([a['pred'],a['alt']]))
                p,r=ev.runhead(net,x,torch.zeros_like(c))
                p=ev.normalize(p)
            assert p.abs().max()<=1.00001 and p[:,0].abs().max()<1e-4
            assert (torch.linalg.det(r)-1).abs().max()<.001
            z=metrics(p,r,y,R)
            errors=ev.angle(r,R)
            ret=(ev.ret(p)-ev.ret(y)).abs().mean((1,2))
            assert z.isfinite().all()
            res=torch.cat((z,errors.quantile(.95,1,keepdim=True),ret[:,None]),1).cpu().numpy()
            for i,v in enumerate(res):rows.append([mode,seed,i//32,i%32,jobs[16+i%32]['id'],int(turns[i%32]),*v])
            if seed==[551,907,177][0]:allres=[];allerr=[]
            allres.append(res);allerr.append(errors.cpu().numpy())
        result=np.array(allres)
        for k,mask in [('all',np.ones(64,bool)),('12',np.arange(64)%32<16),('15',np.arange(64)%32>=16),('turn',np.tile(turns,2)),('orig',np.arange(64)<32),('alt',np.arange(64)>=32)]:
            v=result[:,mask].mean((0,1))
            v[9]=np.percentile(np.array(allerr)[:,mask],95)
            groups.append([mode,k,*v])
            if k=='all':print(mode,np.round(v,4))
        for seed,t,e in zip([551,907,177],allres,allerr):
            v=t.mean(0);v[9]=np.percentile(e,95)
            groups.append([mode,seed,*v])
    for file,h,v in [('rgb','method subset '+cols,groups),('rgb_clips','method seed view clip vmd turn '+cols,rows)]:
        with (H/(file+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(h.split());w.writerows(v)
if __name__=='__main__':main()

