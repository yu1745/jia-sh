from train_dense import *
PART='part' in sys.argv
prefix='part_' if PART else ''
windows=(240,) if PART else (120,240,480)
def load(n):
 m=Dense(PART).cuda().eval()
 m.load_state_dict(torch.load(H/(f'part{n}.pt' if PART else f'w{n}.pt'),weights_only=True,map_location='cuda'))
 return m
def center(z):
 return interp(z,z.new_zeros((len(z),1)))[:,0]
def summary(vals):
 return {k:float(v.float().mean()) for k,v in vals.items()}
@torch.inference_mode()
def evaluate(part):
 x,loc,ids=bank(part)
 src=torch.from_numpy(ids[:,0]).cuda()
 other=src[:,None]!=src[None,:]
 ind=torch.arange(len(loc),device='cuda')
 print(part,len(loc),len(np.unique(ids[:,0])))
 # Independent coarse movement comparison, not class labels.
 a=frames(x,loc,48);hip=a[:,:,11:13].mean(2,True)
 j=torch.cat([(a-hip)[:,:,[0,9,10,15,16]],hip],2)
 trend=F.normalize(j.view(len(j),4,12,6,3).mean(2).diff(dim=1).flatten(1))
 report={'examples':len(loc),'sources':len(np.unique(ids[:,0]))}
 for n in windows:
  m=load(n);vals={}
  def seq(rate=1.,shift=0.,mode='plain'):
   out=[]
   for mid in loc.split(128):
    a=frames(x,mid,n,rate,shift)
    if mode=='reverse':a=a.flip(1)
    if mode=='arms':
     for i in [7,8,9,10]:
      v=a[:,:,i]-a[:,:,5+(i-7)%2];a[:,:,i]-=.55*(v-v.mean(1,True))
    out.append(m(a))
   return torch.cat(out)
  z=seq();p=center(z)
  neigh=(p@p.T).masked_fill(~other,-torch.inf).argmax(1)
  vals['cross_trend']=(trend*trend[neigh]).sum(1)
  vals['reverse_cos']=(p*center(seq(mode='reverse'))).sum(1)
  vals['arm_hit']=(center(seq(mode='arms'))@p.T).argmax(1)==ind
  vals['four_frame_change']=1-(z[:,n//8-1]*z[:,n//8]).sum(1)
  vals['shift_cos']=(p*interp(seq(1.,16.),p.new_full((len(p),1),-16))[:,0]).sum(1)
  # Compare predictions on same network with attention limited to middle 4s.
  short=torch.cat([m(frames(x,b,120)) for b in loc.split(128)])
  vals['outer_effect']=1-(p*center(short)).sum(1)
  short_scores=[]
  for key,rate in [('slow',.75),('fast',1.25)]:
   u=seq(rate);q=center(u)
   vals[key+'_hit']=(q@p.T).argmax(1)==ind
   vals[key+'_cos']=(p*q).sum(1)
   scores=(q@p.T).masked_fill(~other,-torch.inf)
   vals[key+'_cross5']=(scores.topk(5).indices==neigh[:,None]).any(1)
   # Find each of seven source timestamps in a densely sampled altered clip.
   target=torch.arange(-24,25,8,device='cuda')[None].float()
   refs=interp(z,target)
   grid=torch.arange(-36,37,2,device='cuda')[None].float()
   candidates=interp(u,grid)
   found=grid[0,(refs@candidates.transpose(1,2)).argmax(-1)]*rate
   err=(found-target).abs()
   vals[key+'_time4']=(err<=4).float().mean(1)
   vals[key+'_time_mae']=err.mean(1)
   qshort=center(torch.cat([m(frames(x,b,120,rate)) for b in loc.split(128)]))
   short_scores.append(((qshort@center(short).T).argmax(1)==ind).float())
  vals['hit']=(vals['slow_hit'].float()+vals['fast_hit'].float())/2
  vals['cross5']=(vals['slow_cross5'].float()+vals['fast_cross5'].float())/2
  vals['time4']=(vals['slow_time4']+vals['fast_time4'])/2
  vals['short_hit']=torch.stack(short_scores).mean(0)
  report[n]=summary(vals)
  np.savez(P/f'{prefix}{part}{n}.npz',ids=ids,neighbor=ids[neigh.cpu().numpy()],**{k:v.cpu().numpy() for k,v in vals.items()})
  print(n,report[n],flush=True)
 (H/f'{prefix}{part}.json').write_text(json.dumps(report,indent=2))
def intervals():
 d={n:np.load(P/f'test{n}.npz') for n in (120,240,480)}
 ids=d[120]['ids'][:,0];keys=np.unique(ids);rng=np.random.default_rng(349)
 draw=rng.integers(len(keys),size=(5000,len(keys)))
 total=np.array([(ids==k).sum() for k in keys])[draw].sum(1)
 table={}
 for a,b in [(240,120),(480,120),(480,240)]:
  row={}
  for key in ['hit','cross5','time4','cross_trend']:
   delta=d[a][key]-d[b][key]
   sums=np.array([delta[ids==k].sum() for k in keys])
   row[key]=np.quantile(sums[draw].sum(1)/total,[.025,.975]).tolist()
  table[str(a)+'-'+str(b)]=row
 (H/'paired.json').write_text(json.dumps(table,indent=2))
if __name__=='__main__':
 evaluate('dev');evaluate('test')
 if not PART:intervals()
