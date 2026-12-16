"""10 s paired real-track diagnostics. Align window offsets only within one prediction."""
import numpy as np
from recover_cache import coords,project,model
from recover_train import R,P,torch,Head,ortho,SEEDS
from recover_eval import write,choice
from refined_real import cases
from evaluate import angle,yaw,wrap
from real import clips,cv2

def stitch(depth,ix):
    # Each window estimates a relative track. Align overlapping windows by jointly
    # estimating one constant offset per window, separately for the four phases.
    result=np.zeros(300)
    weights=np.hanning(27)[1:-1]
    for phase in range(4):
        take=(ix[:,0]%4)==phase
        jj=ix[take]//4;v=depth[take];n=len(jj)
        mat=np.zeros((n,25,75+n))
        mat[np.arange(n)[:,None],np.arange(25),jj]=1
        mat[np.arange(n),:,75+np.arange(n)]=-1
        a=(mat*weights[None,:,None]).reshape(-1,75+n)
        b=(v*weights).ravel()
        y=np.linalg.lstsq(a[:,1:],b,rcond=None)[0]
        result[phase::4]=np.r_[0,y[:74]]
    # Use the same short smoothing on the four interlaced tracks for both models.
    out=np.convolve(np.pad(result,(3,3),mode='edge'),np.array([1,2,3,4,3,2,1])/16,'valid')
    return out-out[0]

def load_head(m):
    s=choice(m)[0]
    a=Head(m)
    a.load_state_dict(torch.load(R/f'{m}{s}.pt',map_location='cpu',weights_only=True))
    return a.cuda().eval()

@torch.no_grad()
def main():
    frozen=model('E',203)
    nets={m:load_head(m) for m in 'HIJK'}
    rows=[];ix=np.array([start+4*np.arange(25) for start in range(204)])
    weights=np.hanning(27)[1:-1,None]
    for nm,sec,start,end in cases:
        cap=cv2.VideoCapture(str(clips[nm]))
        w,h=int(cap.get(3)),int(cap.get(4));cap.release()
        cache={}
        for keep in [100,75,60]:
            d=dict(np.load(P/f'live_{nm}_{sec}_{keep}.npz'))
            xx=[];sc=[]
            for u in ix:
                a,b=coords(d['z'][u],d['crops'][u],d['score'][u],34,w,h,round(h*keep/100))
                xx.append(a);sc.append(b)
            arrays=[]
            for j in range(0,len(ix),20):
                q=slice(j,j+20)
                batch=[np.stack(xx[q]),d['z'][ix[q]],d['D'][ix[q]],np.stack(sc[q])]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    arrays.append(project(frozen,*[torch.from_numpy(a).cuda() for a in batch]))
            bank=torch.cat(arrays)
            for m in 'EHI':
                pred=bank[:,:,2] if m=='E' else nets[m](bank)
                z=stitch(pred.cpu().numpy(),ix)
                cache[f'{m}_z{keep}']=z
                cache[f'{m}_step{keep}']=np.diff(pred.cpu().numpy()[:,::4],axis=1)
            for m in 'EJK':
                p=bank[:,:,3:9] if m=='E' else nets[m](bank)
                r=np.zeros((300,6))
                np.add.at(r,ix.ravel(),(p.cpu().numpy()*weights).reshape(-1,6))
                cache[f'{m}_r{keep}']=ortho(torch.from_numpy(r)).numpy()
            mid=slice(75,225)
            for m in 'EHIJK':
                if m in 'EJK':
                    r=cache[f'{m}_r{keep}']
                    gap=angle(r[mid],cache[f'{m}_r100'][mid]).mean()
                    d_yaw=wrap(np.diff(yaw(r)))[(start-sec)*30:(end-sec)*30]
                if m in 'EHI':
                    z=cache[f'{m}_z{keep}'][mid]
                    delta=cache[f'{m}_step{keep}']-cache[f'{m}_step100']
                rows.append(dict(clip=nm,sec=sec,keep=keep,mode=m,
                          rotation_gap=gap if m in 'EJK' else '',net_yaw=d_yaw.sum() if m in 'EJK' else '',
                          max_yaw_step=max(abs(d_yaw)) if m in 'EJK' else '',
                          depth_step_gap=1000*abs(delta).mean() if m in 'EHI' else '',
                          depth_span=1000*np.ptp(z) if m in 'EHI' else ''))
        np.savez(R/f'{nm}_{sec}.npz',**cache)
        print('live',nm,sec,flush=True)
    write('real.csv',rows)
if __name__=='__main__':main()
