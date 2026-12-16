from segment import *
from clocknet import normalized
adaptive='adaptive' in sys.argv
prefix='adaptive_' if adaptive else ''
def track(m,x):
 a,b=profiles(m,x)
 if adaptive:a=normalized(m,x)
 return a,get(a,b,1.3 if adaptive else 1.4)
@torch.inference_mode()
def run():
 m=detector();met={}
 for part in ['test','dev','train']:
  rows=[];dur=[];snippets=[];profiles_out={}
  for k,start,x in runs(part):
   n=x.shape[1];t=torch.arange(n,device='cuda').float()
   a,cuts=track(m,x)
   if part=='test':
    profiles_out[f'{k}_{start}']=a
    for name,u in [('slow',torch.arange(0,n-1,.75,device='cuda')),('fast',torch.arange(0,n-1,1.25,device='cuda')),('rhythm',t+7*torch.sin(t/32)),('offset',t[17:])]:
     y=resample(x,u[None]);_,other=track(m,y);u=u.cpu().numpy()
     for typ,ix in cuts.items():
      l=ix[(ix>u[0]+45)&(ix<u[-1]-45)]
      r=u[other[typ]];r=r[(r>u[0]+45)&(r<u[-1]-45)]
      for tol in (2,4):
       key=f'{name}_{typ}_{tol}'
       met[key]=np.array(match(l,r,tol))+met.get(key,0)
   edges=np.r_[0,cuts['model'],n]
   dur.extend(np.diff(edges))
   for lo,hi in zip(edges[:-1],edges[1:]):rows.append([int(k),int(start+lo),int(start+hi),round(float(a[lo]),4) if lo else 0,int(lo==0),int(hi==n)])
   beg=torch.tensor(edges[:-1],device='cuda')[:,None];end=torch.tensor(edges[1:],device='cuda')[:,None]-1
   t0=torch.linspace(-.5,.5,24,device='cuda')
   # Resampled segment and three centered physical-time contexts.
   times=torch.stack([(beg+end)*.5+t0*s for s in [end-beg,11,47,95]],1).clamp(0,n-1)
   snippets.append(resample(x,times.reshape(1,-1)).view(-1,4,24,17,3).half().cpu())
  np.save(P/(prefix+part+'_clips.npy'),torch.cat(snippets).numpy())
  np.savetxt(H/(prefix+part+'_segments.csv'),rows,fmt=['%d','%d','%d','%.4f','%d','%d'],delimiter=',',header='vmd,start,end_exclusive,score,run_start,run_end',comments='')
  print(part,len(rows),np.quantile(dur,[0,.1,.25,.5,.75,.9,.99,1]),np.mean(dur),sum(np.array(dur)>96),flush=True)
  if part=='test':
   np.savez_compressed(P/(prefix+'scores.npz'),**profiles_out)
   result={key:dict(matches=int(r),original=int(o),changed=int(c),f1=float(2*r/(o+c))) for key,(r,o,c) in met.items()}
   (H/(prefix+'boundary_eval.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()

