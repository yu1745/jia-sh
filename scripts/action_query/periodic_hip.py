"""Offline cadence verification. The amplitude head stays unchanged."""
from hip_flow import cache,base,np,json
from scipy.ndimage import gaussian_filter1d
dest=base/'periodic'
dest.mkdir(exist_ok=True)
def verify(flow,relative=None):
 raw=flow[:,0]-flow[:,2] if relative is None else relative
 good=np.isfinite(raw)
 mask=np.zeros(len(raw),bool)
 if not good.any():return mask
 x=np.interp(np.arange(len(raw)),np.flatnonzero(good),raw[good])
 v=gaussian_filter1d(np.clip(x,-.25,.25),.8)
 # A complete alternating half-wave must return to zero.
 # Include the onset/offset of a burst adjoining silence, for either initial sign.
 sign=np.sign(v)
 sign[np.abs(v)<.0005]=0
 edges=np.flatnonzero(np.diff(sign))+1
 edges=edges[np.r_[True,np.diff(edges)>1]] if len(edges) else edges
 for i in range(len(edges)-4):
  e=edges[i:i+5]
  lo,hi=e[0],e[-1]
  lens=np.diff(e)
  if lens.min()<2 or lens.max()>13 or lens.max()>2.6*lens.min():continue
  periods=e[2:]-e[:-2]
  if periods.min()<6 or periods.max()>22 or periods.max()>1.45*periods.min():continue
  if good[lo:hi].mean()<.8:continue
  signed=np.array([v[l:r].sum() for l,r in zip(e,e[1:])])
  if np.any(signed[1:]*signed[:-1]>=0):continue
  # Excursion relative to torso length. Reject one-off impulses and weak jitter.
  size=np.abs(signed)
  if size.min()<.028 or size.min()<.23*size.max():continue
  if np.abs(np.nan_to_num(flow[lo:hi,0])).sum()<.36*size.sum():continue
  # Compare successive cycles on a common phase grid.
  a,b=[np.interp(np.linspace(l,r,24,endpoint=False),np.arange(len(v)),v) for l,r in [(lo,e[2]),(e[2],hi)]]
  if np.corrcoef(a,b)[0,1]<.63:continue
  mask[lo:hi]=True
 return mask
def run():
 stats={}
 for key in ('full1','full2','korean','black','red','portrait','real'):
  flow=np.load(cache/f'{key}.npy')
  m=verify(flow)
  # A second estimate of relative displacement when clothing is untextured.
  tr=np.array(json.loads((base/'natural'/f'{key}.json').read_text()))
  aspect={'red':16/9,'black':852/480,'real':608/940,'portrait':7/12,'korean':224/378}.get(key,480/852)
  phase=(np.arange(len(flow)+1)+.5)*6/15-.5
  trace=np.interp(phase,np.arange(len(tr)),(tr[:,2]-tr[:,4])*aspect/tr[:,7])
  m|=verify(flow,np.diff(trace))
  # Reject large whole-body direction changes in a local context.
  from scipy.ndimage import maximum_filter1d,minimum_filter1d
  stem=dict(red='wide',portrait='wide',black='occlusion',full1='first',full2='second',korean='hip').get(key)
  path=base.parents[1]/'outputs'
  file=path/'semantic_v4/real'/f'{stem}.npz' if stem else path/'vision191/v4_full.npz'
  yaw=np.unwrap(np.load(file)['axes'][:,5],period=360)
  span=maximum_filter1d(yaw,55)-minimum_filter1d(yaw,55)
  m&=span[1::2][:len(m)]<90
  src=np.loadtxt(base/'knee'/f'{key}_step.csv',delimiter=',',skiprows=1)
  t=src[:,0]
  keep=m[np.minimum(np.floor(t*15).astype(int),len(m)-1)]
  result=src.copy();result[:,1]*=keep
  np.savetxt(dest/f'{key}.csv',result,delimiter=',',header='center_sec,hip,squat,arm,bend',comments='')
  assert np.array_equal(result[:,2:],src[:,2:])
  records=stats[key]={}
  for label,l,r in [('all',0,400)]+({'korean':[('front',3,11),('hands',11,15),('back',20,33)],'full2':[('step',19.5,21)],'red':[('turn',23.7,25.4),('hold',26,34)],'real':[('twist',12,14)]}.get(key,[])):
   s=(t>=l)&(t<r)
   a,b=src[s,1],result[s,1]
   records[label]=[round(float(z),3) for z in [a.mean(),b.mean(),(a>=.25).mean(),(b>=.25).mean()]]
  print(key,records)
 (dest/'report.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':run()
