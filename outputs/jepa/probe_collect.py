from probe_native import *
@torch.inference_mode()
def collect(name):
 isr=name=='resnet'
 data=plan();jobs=sum([data[k] for k in ('train','dev','full','full02','full04')],[])
 ids=list(range(237,2001))+list(range(237))
 m=resnet() if isr else restore_head('k6_space')[0]
 net=m if isr else m.a
 prev=np.load(T/(name+'.npy'))
 out={k:bank(name,k,d) for k,d in [('map',864 if isr else 1152),('pre',256),('hidden',256),('token',32)]}
 if isr:out['native']=bank(name,'native',84*448)
 rec={}
 def reg(k):
  def store(mod,inputs,x):rec[k]=x
  return store
 (net.fuse if isr else net.spatial).register_forward_hook(reg('map'))
 net.project.register_forward_hook(reg('pre'))
 net.blocks.register_forward_hook(reg('hidden'))
 if isr:
  def tap(mod,inputs):
   rec['native']=F.avg_pool2d(inputs[0],2).permute(0,2,3,1)
  net.fuse.register_forward_pre_hook(tap)
 t=time.time();mins=[]
 for i in range(0,len(ids),4):
  if isr:
   x=np.stack([frames(c).reshape(60,4,192,112,3).transpose(0,2,3,1,4).reshape(60,192,112,12) for c in jobs[i:i+4]])
   z=encode(net,torch.from_numpy(x).cuda())
  else:z=m(arrays(ids[i:i+4],6,True).cuda())[0]
  cos=(z*torch.tensor(prev[i:i+len(z)],device='cuda')).sum(-1).mean(1)
  mins.append(float(cos.min()))
  rec['token']=z
  for k,v in out.items():v[i:i+len(z)]=rec[k].reshape(len(z),60,-1).half().cpu().numpy()
  if not i%200:print(name,i,min(mins),round(time.time()-t,1),flush=True)
 assert min(mins)>.998
 for v in out.values():v.flush()
 print(name,'complete',min(mins),flush=True)
 (U/(name+'.ready')).write_text(str(min(mins)))
if __name__=='__main__':
 for n in ('k6_space','resnet'):
  if not (U/(n+'.ready')).exists():collect(n)
