from decoder import *
sys.path[:0]=[str(O/'pure'),str(O/'distill'),str(O)]
from pure_net import create,packed,Q
from distill import encode,camera,teacher,targets
import vmd6 as v
from scipy.spatial.transform import Rotation
sources={c['id']:c for c in json.loads((O/'sixh/sources.json').read_text())}
roles={c['id']:c['role'] for c in json.loads((O/'lexicon/split.json').read_text())}
def truth(c):
 i=c['id'];start=c['start']
 raw=Path(sources[i]['file']).read_bytes()
 keys=np.frombuffer(raw,dtype='S15,V96',count=int.from_bytes(raw[50:54],'little'),offset=54)['f0']
 names={k.split(b'\0')[0] for k in set(keys.tolist())}
 def has(k):return k.encode('cp932') in names
 high=has(v.HIGH) or has(v.CHEST)
 alpha=.6 if has(v.LOW) and high else float(high)
 a=np.fromfile(W/f'sixh/motion/{i}.raw','f',count=240*87,offset=start*348).reshape(240,87).astype(float)
 q=v.mix(v.unit(a[:,13:17]),v.unit(v.mul(a[:,17:21],a[:,21:25])),alpha)
 C=camera(c)
 r=C@Rotation.from_quat(q).as_matrix()
 p=a[:,10:13]@C.T*.105
 assert abs(c['aim']-c['height'])<1e-6
 return np.c_[p-p[0],r.reshape(240,9)].astype('f')
@torch.no_grad()
def cache():
 cs=[c for c in json.loads((O/'pure/plan.json').read_text()) if (Q/f"{c['index']}.npy").exists()]
 jobs=json.loads((O/'distill/full.json').read_text())
 assert all(roles[c['id']]=='train' for c in cs)
 assert all(roles[c['id']]=='test' for c in jobs)
 assert len(set(c['id'] for c in cs+jobs))==len(cs)+len(jobs)
 y=np.stack([truth(c) for c in cs]);test=np.stack([truth(c) for c in jobs])
 print(len(y),len(test),'max step',np.linalg.norm(np.diff(y[:,:,:3],axis=1),axis=2).max())
 gold=np.load(O/'distill/full_vectors.npz')['target']
 observed=np.load(Q/'predictions.npz')
 for key in ['full','full02','full04']:
  assert observed[key+'_long'].shape==gold.shape
 t=teacher(); check=torch.cat([t(a.cuda()) for a in targets([dict(c,start=c['start']+68) for c in jobs]).split(4)]).cpu().numpy()
 print('teacher max diff',abs(check-gold).max(),'min cosine',(check*gold).sum(-1).min())
 assert np.allclose(check,gold,atol=.001)
 for c in jobs[:3]:
  a,_=v.extract(Path(sources[c['id']]['file']).read_bytes())
  r=camera(c)@Rotation.from_quat(a['rotation_xyzw'][c['start']:c['start']+240]).as_matrix()
  assert np.allclose(r,truth(c)[:,3:].reshape(-1,3,3),atol=2e-5)
 m=create('long').eval();pred=[]
 for k in range(0,len(cs),4):
  x=np.stack([packed(np.load(Q/f"{c['index']}.npy")) for c in cs[k:k+4]])
  pred.append(encode(m,torch.from_numpy(x).cuda()).cpu().numpy())
  if not k%100:print(k,flush=True)
 x=np.concatenate(pred)
 dev=np.arange(len(cs))%20==0
 np.savez(P/'rgb.npz',x=x,y=y,dev=dev,test=test,gold=gold,train_ids=[c['id'] for c in cs],test_ids=[c['id'] for c in jobs])
 print('cached',len(x)-dev.sum(),dev.sum())
def load(name):
 with np.load(P/'rgb.npz') as data:
  if name in ['train','dev']:
   mask=data['dev']==(name=='dev')
   x,y=data['x'][mask],data['y'][mask]
  else:
   x=data['gold'] if name=='gold' else np.load(Q/'predictions.npz')[name+'_long']
   y=data['test']
 assert np.isfinite(x).all() and np.isfinite(y).all()
 return tuple(torch.as_tensor(a,device='cuda') for a in [x.astype('f').reshape(-1,32),y.reshape(-1,4,12),np.arange(len(x))*60])
if __name__=='__main__':cache()
