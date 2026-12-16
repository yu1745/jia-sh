from test_motion import *
def data(ids,net):
    clips=torch.cat([windows(original(k),48) for k in ids])
    local=clips-center(clips).unsqueeze(2)
    s=local[:,:,[9,10,15,16]].diff(dim=1).norm(dim=-1).mean((1,2))*30
    t=tilt(clips).amax(1).rad2deg()
    reps=descriptors(clips,net)
    return reps,torch.stack([t,s],1)
@torch.no_grad()
def main():
    torch.set_num_threads(3)
    net={k:load(k,dev) for k in ('recon','joint')}
    tr,y=data(TRAIN,net);val,v=data(DEV,net);test,t=data(TEST,net)
    rows=[]
    for key in tr:
        a=tr[key].double()
        xm=a.mean(0);ym=y.double().mean(0)
        x=a-xm
        for k,name in enumerate(['peak_tilt_deg','limb_speed_m_s']):
            candidates=[]
            for l in [1e-4,.001,.01,.1,1,10,100]:
                w=torch.linalg.solve(x.T@x+l*torch.eye(x.shape[1],device=dev),x.T@(y[:,k]-ym[k]).double())
                pred=lambda d:(d[key].double()-xm)@w+ym[k]
                candidates.append((float((pred(val)-v[:,k]).abs().mean()),l,pred(test)))
            _,l,p=min(candidates,key=lambda u:u[0])
            r=t[:,k].double()
            row=[key,name,l,len(r),float((r-ym[k]).abs().mean()),float((p-r).abs().mean()),float(1-((r-p)**2).sum()/((r-r.mean())**2).sum())]
            print(row);rows.append(row)
    write('probe','model measurement lambda framesets mean_baseline_mae test_mae r2',rows)
    rows=[]
    with open(HERE/'sweep.csv') as f:raw=list(csv.DictReader(f))
    for model in ['pca','recon','joint']:
        for task in ['tilt','speed']:
            d=[x for x in raw if x['model']==model and x['task']==task]
            a=np.array([[float(x['target']),float(x['decoded'])] for x in d]).reshape(7 if task=='tilt' else 5,-1,2)
            delta=np.diff(a,axis=0)
            row=[model,task,len(a[0]),np.abs(a[:,:,1]-a[:,:,0]).mean(),np.abs(a[-1,:,1]-a[-1,:,0]).mean(),int((delta[:,:,0]*delta[:,:,1]>0).sum()),delta[:,:,0].size,int((delta[:,:,0]>0).sum())]
            print(row);rows.append(row)
    write('sweep_summary','model task clips mae max_scale_mae order_matches pairs target_increases',rows)
if __name__=='__main__':main()
