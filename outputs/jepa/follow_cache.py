from infer_stride import *
from features import frames
E=J/'followup';E.mkdir(exist_ok=True)
T=P/'followup';T.mkdir(exist_ok=True)
def resnet():
 net=create('long').eval()
 net.load_state_dict(torch.load(D/'e2e/encoder.pt',weights_only=True,map_location='cpu')['state'])
 return net
@torch.inference_mode()
def cache_all():
 cs=plan();jobs=cs['train']+cs['dev'];t=time.time()
 gt=np.stack([truth(c) for c in jobs])
 data=np.load(W/'axes32/rgb.npz')
 assert np.array_equal(data['train_ids'][data['dev']],[x['id'] for x in cs['dev']])
 np.save(T/'targets.npy',np.concatenate([gt]+[data['test']]*3))
 net=resnet();buf=[]
 for i in range(0,len(jobs),4):
  x=np.stack([frames(c).reshape(60,4,192,112,3).transpose(0,2,3,1,4).reshape(60,192,112,12) for c in jobs[i:i+4]])
  buf.append(encode(net,torch.from_numpy(x).cuda()).cpu().numpy())
  if i%200==0:print('ResNet',i,time.time()-t,flush=True)
 a=np.load(D/'predictions.npz')
 np.save(T/'resnet.npy',np.concatenate(buf+[a[tag].reshape(-1,60,32) for tag in ['full','full02','full04']]))
 m=restore_head('k6_space')[0]
 idx=list(range(237,2001))+list(range(237));buf=[]
 for i in range(0,len(idx),4):
  buf.append(m(arrays(idx[i:i+4],6,True).cuda())[0].cpu().numpy())
  if i%200==0:print('VJEPA',i,time.time()-t,flush=True)
 np.save(T/'k6_space.npy',np.concatenate(buf))
if __name__=='__main__':cache_all()
