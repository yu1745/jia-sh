from segment import *
def normalized(m,x):
 # Reparameterize by smoothed distance traveled in joint space before scoring.
 d=(x[:,1:]-x[:,:-1]).square().mean((2,3)).sqrt()[0]*30
 rate=F.avg_pool1d(d[None,None],13,1,6,count_include_pad=False)[0,0].div(.54).clamp(.12,3.8)
 clock=F.pad(rate.cumsum(0),(1,0))
 n=max(48,round(clock[-1].item())+1)
 t=torch.linspace(0,1,n,device=x.device)*clock[-1]
 i=torch.searchsorted(clock,t).clamp(1,len(clock)-1)
 u=(i-1)+(t-clock[i-1])/(clock[i]-clock[i-1])
 a=m(resample(x,u[None]))[0]
 s=standard(gaussian_filter1d(a.cpu().numpy(),1.5))
 return np.interp(clock.cpu().numpy(),t.cpu().numpy(),s)
@torch.inference_mode()
def tune():
 m=detector();tracks=[normalized(m,x) for _,_,x in runs('dev')]
 for h in [1.1,1.2,1.3,1.4,1.5]:
  d=np.concatenate([np.diff(np.r_[0,pick(v,h),len(v)]) for v in tracks])
  print(h,len(d),np.percentile(d,[5,50,95,99]),d.mean(),d.max())
if __name__=='__main__':tune()
