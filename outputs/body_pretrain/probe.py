"""Diagnostic use of ideal projected regions vs model-predicted heatmaps."""
from body import Body,targets,torch,F,nn,H,W,np,csv,jobs
from pretrain import P
@torch.no_grad()
def probe():
    torch.set_num_threads(3)
    x=torch.stack([torch.tensor(np.load(P/f'v{i}.npy',mmap_mode='r')[16:48],device='cuda') for i in [0,1]])
    u=torch.tensor(np.stack([targets(c)[1] for c in jobs[16:48]]),dtype=torch.float32,device='cuda').view(32,25,4,17,2).mean(2)
    summaries=[]
    for seed in [551,907,177]:
        for tag in ['heat','global','parts','combined']:
            m=Body().eval()
            m.load_state_dict(torch.load(H/f'{tag}{seed}_ssl.pt',weights_only=True,map_location='cpu'));m.cuda()
            # 3 nonoverlapping 32-frame test windows, 2 descriptors per limb per window.
            errors=[];positive=[];predicted=[];matching=[]
            for t in (0,8,16):
                clips=x[:,:,t:t+8].flatten(0,1)
                uv=u[:,t:t+8].repeat(2,1,1,1).flatten(0,1)
                feats=[]
                for b in clips.split(8):
                    feat=m.stem((b.float()/127.5-1).flatten(0,1).permute(0,3,1,2))
                    feats.append(feat)
                f=torch.cat(feats)
                hm=m.heat(f).flatten(2).softmax(-1)
                est=hm@m.grid
                e=((est-uv)*m.scale*8).norm(dim=-1).index_select(1,m.ends[:4])
                errors.append(e.cpu().numpy())
                if tag in ['parts','combined']:
                    for keypoints,scores in [(uv,positive),(est,predicted)]:
                        sq=((keypoints[:, :,None]-m.grid)*m.scale).square().sum(-1)
                        w=(-sq.index_select(1,m.ends)/1.5).softmax(-1)
                        roi=(w@f.flatten(2).transpose(1,2)).reshape(64,2,2,2,2,4,64).mean(3)
                        z=F.normalize(m.part(roi.permute(0,1,4,2,3,5).reshape(-1,256)),dim=1).reshape(2,32,2,4,64)
                        # candidate is same time and same clip in the opposite render.
                        sim=torch.einsum('btld,btkd->btlk',z[0],z[1])
                        d=sim.diagonal(dim1=-2,dim2=-1)
                        alt=sim.gather(-1,(torch.arange(4,device='cuda')^1).view(1,1,4,1).expand(32,2,-1,-1)).squeeze(-1)
                        scores.append((d>alt).float().mean((0,1)).reshape(2,2).mean(1).cpu().numpy())
            def paired(v):return np.mean(v,0).tolist() if v else ['','']
            row=[tag,seed,*np.concatenate(errors).mean(0).reshape(2,2).mean(1),*paired(positive),*paired(predicted)]
            print(row,flush=True);summaries.append(row)
    with open(H/'pretrain_probe.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow('method seed hand_px foot_px roi_hand_correct roi_foot_correct estimated_hand_correct estimated_foot_correct'.split());w.writerows(summaries)
if __name__=='__main__':probe()

