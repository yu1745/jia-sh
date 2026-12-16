from fit import *
@torch.no_grad()
def main():
    torch.set_num_threads(3)
    net=ev.load_net('gap_transformer')
    c,p,r=labels(jobs[16:48])
    turns=np.ptp(np.unwrap(ev.euler(r)[:,:,2].cpu().numpy(),period=360,axis=1),axis=1)>=60
    cols='rot roll pitch yaw x_mm y_mm z_mm nx ny nz return_mae norm mm shoulder_deg hip_deg spine_mm torso_mm all_mm above45_pct'
    rows=[]; summary=[];group=[]
    for name in sys.argv[1:] or ['warm','control','axis']:
        for suffix in ([''] if name=='warm' else ['','six']):
            tag=name+suffix
            result=[];errors=[]
            for seed in [551,907,177]:
                path=(H.parent/'visual_pretrain' if name=='warm' else H)/f'{name}{seed}{suffix}.npz'
                with np.load(path) as a:
                    x=ev.tensor(np.concatenate([a['pred'],a['alt']]))
                    y=ev.tensor(np.tile(a['gt'],(2,1,1,1)))
                pred,rot=ev.runhead(net,x,c.repeat(2,1,1))
                rr=r.repeat(2,1,1,1)
                m=ev.metrics(pred,rot,p.repeat(2,1,1),rr)
                err=ev.angle(rot,rr)
                aa,bb=axes(x),axes(y)
                deg=torch.nn.functional.cosine_similarity(aa,bb,dim=-1).clamp(-1,1).acos().rad2deg().mean(1)
                j=(x-y).norm(dim=-1).mean(1)*1000
                res=torch.cat((m,m[:,7:10].mean(1,True),m[:,4:7].mean(1,True),deg[:,:2],(aa-bb)[:,:,2].norm(dim=-1).mean(1,True)*1000,j[:,[5,6,11,12]].mean(1,True),j.mean(1,True),(err>45).float().mean(1,True)*100),1).cpu().numpy()
                for i,v in enumerate(res):rows.append([tag,seed,i//32,i%32,jobs[16+i%32]['id'],int(turns[i%32]),*v])
                result.append(res);errors.append(err.cpu().numpy())
                group.append([tag,str(seed),*res.mean(0)])
            result=np.array(result)
            for k,mask in [('12',np.arange(64)%32<16),('15',np.arange(64)%32>=16),('turn',np.tile(turns,2)),('orig',np.arange(64)<32),('alt',np.arange(64)>=32)]:
                group.append([tag,k,*result[:,mask].mean((0,1))])
            summary.append([tag,*result.mean((0,1)),np.percentile(errors,95)])
            print(tag,np.round(summary[-1][1:],4))
    for file,h,v in [('summary','method '+cols+' p95',summary),('groups','method subset '+cols,group),('clips','method seed view clip vmd turn '+cols,rows)]:
        with (H/(file+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(h.split());w.writerows(v)
if __name__=='__main__':main()

