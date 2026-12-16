from train import *
def write(name,header,rows):
    with open(HERE/(name+'.csv'),'w',newline='') as h:
        w=csv.writer(h);w.writerow(header.split());w.writerows(rows)
def tags(j):
    hand=j[:,:,9:11,1]-j[:,:,5:7,1]
    foot=j[:,:,15,1]-j[:,:,16,1]
    side=j[:,:,11]-j[:,:,12]
    y=torch.atan2(side[:,:,2],side[:,:,0])
    dy=y.diff(dim=1)
    turn=torch.atan2(dy.sin(),dy.cos()).sum(1).abs().rad2deg()
    lift=hand[:,-8:].mean(1)-hand[:,:8].mean(1)
    return torch.stack([(hand[:,:,0]>.04).sum(1)>=6,(hand[:,:,1]>.04).sum(1)>=6,
        (foot>.12).sum(1)>=5,(foot<-.12).sum(1)>=5,
        (tilt(j).rad2deg()>15).sum(1)>=6,turn>40,
        lift[:,0]>.25,lift[:,1]>.25,lift[:,0]<-.25,lift[:,1]<-.25],1)
names='left_hand_high right_hand_high left_foot_up right_foot_up lean turn left_hand_rise right_hand_rise left_hand_drop right_hand_drop'.split()
def descriptors(j,net):
    x,v=features(j)
    side=j[:,24,11]-j[:,24,12]
    rot=yaw(torch.atan2(side[:,2],side[:,0]))
    aligned=features(j@rot[:,None].transpose(-1,-2))[0]
    def pool(z):return F.normalize(z.reshape(len(j),3,4,-1).mean(2).flatten(1),dim=1)
    return dict(pca=pool((x-net['joint'].mean)@net['joint'].basis),recon=pool(net['recon'].encode(x)),
        aligned=pool(net['recon'].encode(aligned)),joint_pose=pool(net['joint'].encode(x)),
        contrast=net['joint'].descriptor(net['joint'].encode(x)))
def evaluate_retrieval(net):
    src=torch.cat([windows(original(k),180) for k in TEST])
    torch.manual_seed(547)
    results=[]
    for seed in range(10):
        for key,z in descriptors(pair(src),net).items():
            a,b=z.chunk(2)
            for s in [a@b.T,b@a.T]:
                rank=(s>s.diag()[:,None]).sum(1)+1
                results.append([key,seed,len(s),(rank==1).float().mean().item(),(rank<=5).float().mean().item()])
    write('pairs','method trial candidates recall1 recall5',results)
    clips=[windows(original(k),48) for k in TEST]
    labels=[tags(j) for j in clips];reps=[descriptors(j,net) for j in clips]
    rows=[]
    for q,g in [(0,1),(1,0)]:
        for key,z in reps[q].items():
            sim=z@reps[g][key].T
            for i,name in enumerate(names):
                a,b=labels[q][:,i],labels[g][:,i]
                if min(a.sum(),b.sum())<5:continue
                hits=b[sim[a].argsort(1,descending=True)].float()
                ap=((hits.cumsum(1)/torch.arange(1,len(b)+1,device=dev))*hits).sum(1)/b.sum()
                rows.append([key,TEST[q],name,int(a.sum()),int(b.sum()),len(b),b.float().mean().item(),hits[:,:5].mean().item(),ap.mean().item()])
    write('cross','method query_id event queries positives gallery prevalence precision5 map',rows)
    for key in reps[0]:
        print(key,'pairs',np.mean([r[-2:] for r in results if r[0]==key],0),'cross',np.mean([r[-3:] for r in rows if r[0]==key],0),flush=True)
def evaluate_recon(net):
    rows=[];sweeps=[]
    src=torch.cat([windows(original(k),180) for k in TEST])
    o=torch.ones(len(src),device=dev)
    orig=torch.cat([windows(original(k),120) for k in TEST])
    sel=tilt(src[:,:120]).amax(1).rad2deg()>=20
    for name in ['pca','recon','joint']:
        m=net.get(name,net['joint'])
        def encode_decode(j):
            x,v=features(j)
            r=(x-m.mean)@m.basis@m.basis.T+m.mean if name=='pca' else m.decode(m.encode(x))
            return restore(r,v)
        for group,j in [('original',orig),('fast',synth(src,o*1.5,o,o*0,o))]:
            j=j-center(j)[:,:1,None]
            r=encode_decode(j)
            e=(r-j).norm(dim=-1)*1000
            ve=(r-j).diff(dim=1).norm(dim=-1)*30000
            speed=lambda a:a.diff(dim=1).norm(dim=-1)*30000
            vals=[e.mean(),e.quantile(.95),e[:,:,[9,10]].mean(),ve.mean(),(speed(r)-speed(j)).abs().mean(),(tilt(j)-tilt(r)).abs().mean().rad2deg()]
            row=[name,group,len(j)*120,*[float(v) for v in vals]]
            print(row,flush=True);rows.append(row)
        for task,factors in [('tilt',[.5,.625,.75,.875,1,1.125,1.25]),('speed',[.6,.8,1,1.2,1.5])]:
            for f in factors:
                j=synth(src,o*(f if task=='speed' else 1),o*(f if task=='tilt' else 1),o*0,o)
                r=encode_decode(j)
                def metric(a):
                    if task=='tilt':return tilt(a).amax(1).rad2deg()[sel]
                    # Mean limb speed relative to body over the same source-time interval.
                    a=a-center(a).unsqueeze(2)
                    return a[:,:(61 if f==.6 else round(36/f)+1),[9,10,15,16]].diff(dim=1).norm(dim=-1).mean((1,2))*30
                t,h=metric(j),metric(r)
                sweeps.extend([[name,task,f,i,float(x),float(y)] for i,(x,y) in enumerate(zip(t.cpu(),h.cpu()))])
    write('reconstruction','model set frames joint_mm p95_mm hands_mm velocity_mm_s speed_mm_s tilt_deg',rows)
    write('sweep','model task scale clip target decoded',sweeps)
@torch.no_grad()
def main():
    torch.set_num_threads(3)
    net={k:load(k,dev) for k in ('recon','joint')}
    evaluate_recon(net);evaluate_retrieval(net)
    for k in TRAIN+DEV+TEST:
        j=original(k)
        tok=embed(net['joint'],j)
        assert torch.isfinite(reconstruct(net['joint'],tok)).all()
        np.savez_compressed(HERE/f'{k}.npz',**{k:v.cpu().numpy() for k,v in tok.items()})
if __name__=='__main__':main()

