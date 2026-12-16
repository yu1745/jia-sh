"""Diagnostic for low-resolution RGB reconstruction. Evaluate only hidden cells."""
from pretrain import *
@torch.no_grad()
def main():
    src=np.load(P/'v0.npy',mmap_mode='r')
    trials=[]
    for seed in [551,907,177]:
        for mode in ['masked','joint']:
            m=SSL()
            m.load_state_dict(torch.load(H/f'{mode}{seed}_ssl.pt',weights_only=True,map_location='cpu'))
            m=m.cuda().eval()
            outputs=[]
            m.decoder.register_forward_hook(lambda module,inputs,out:outputs.append(out.float()))
            torch.manual_seed(2317)
            totals=torch.zeros(3,3,device='cuda')
            for offset in [0,8,16]:
                for start in range(16,48,8):
                    x=torch.tensor(src[start:start+8,offset:offset+8],device='cuda').float()/127.5-1
                    mask=torch.rand(8,4,12,7,1,device='cuda')<.5
                    m(x,mask)
                    pred=outputs.pop()
                    y=F.avg_pool2d(x.flatten(0,1).permute(0,3,1,2),8).reshape(8,T,12,24,14).transpose(1,2)
                    hide=mask.permute(0,4,1,2,3).repeat_interleave(2,2).repeat_interleave(2,3).repeat_interleave(2,4)
                    # Temporal variation is computed on ground truth solely for scoring.
                    moving=y.std(2,keepdim=True).mean(1,keepdim=True)>.08
                    # Temporal mean of visible cells; fallback uses the mean visible colour of the clip.
                    visible=(~hide).float()
                    count=visible.sum(2,keepdim=True)
                    mean=(y*visible).sum(2,keepdim=True)/count.clamp_min(1)
                    avg=(y*visible).sum((2,3,4),keepdim=True)/visible.sum((2,3,4),keepdim=True)
                    mean=torch.where(count>0,mean,avg)
                    for i,k in enumerate([hide,hide&moving,hide&~moving]):
                        totals[i,0]+=((pred-y).abs().mean(1,keepdim=True)*k).sum()
                        totals[i,1]+=((mean-y).abs().mean(1,keepdim=True)*k).sum()
                        totals[i,2]+=k.sum()
            err=(totals[:,:2]/totals[:,2:]*127.5).cpu().numpy()
            trials.append([mode,seed,*err.flatten().tolist(),float(totals[1,2]/totals[0,2])])
            print(mode,seed,err.flatten(),trials[-1][-1],flush=True)
    with open(H/'masked_pixels.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow('method seed all temporal_mean moving moving_mean still still_mean moving_fraction'.split());w.writerows(trials)
if __name__=='__main__':main()
