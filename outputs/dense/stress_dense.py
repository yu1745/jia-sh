from evaluate_dense import *
def queries(x,mid,n,mode):
 if mode=='async':
  a=frames(x,mid,n)
  left=frames(x,mid,n,shift=-6.)
  right=frames(x,mid,n,shift=6.)
  a[:,:,[7,9]]=left[:,:,[7,9]]-left[:,:,5:6]+a[:,:,5:6]
  a[:,:,[8,10]]=right[:,:,[8,10]]-right[:,:,6:7]+a[:,:,6:7]
  return a
 if mode=='tempo':
  u=torch.arange(n,device='cuda')-(n-1)/2
  rate=1+.38*torch.sin(u/19)
  return frames(x,mid,n,shift=7.22*(1-torch.cos(u/19))[None])
 return frames(x,mid,n,rate=mode)
@torch.inference_mode()
def run():
 x,loc,ids=bank('test');report={}
 for n in windows:
  m=load(n);r={};report[n]=r
  off=torch.arange(-24,25,8,device='cuda')[None].float()
  def get(mode):
   return torch.cat([interp(m(queries(x,t,n,mode)),off) for t in loc.split(128)])
  ref=get(1.).flatten(0,1)
  for mode in [.6,1.35,'tempo','async']:
   q=get(mode)[:,3];sim=q@ref.T
   hit=sim.argmax(1);true=torch.arange(len(hit),device='cuda')*7+3
   r[str(mode)]=dict(exact=(true==hit).float().mean().item(),same_region=(true//7==hit//7).float().mean().item(),cos=sim[:,3::7].diag().mean().item())
  print(n,r,flush=True)
 (H/(prefix+'stress.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
