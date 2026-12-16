from decoder import *
from rgbdata import truth,create,packed,Q,encode,targets,teacher,load
from compare_heads import per_clip,keys
from distill import swap
import copy
D=H/'joint';D.mkdir(exist_ok=True)
def head(tag='large'):
 m=Decoder(288,6).cuda()
 m.load_state_dict(torch.load(H/tag/'decoder.pt',map_location='cpu',weights_only=True)['state'])
 return m
def dataset(x,y):
 return x.reshape(-1,32),y.reshape(-1,4,12),torch.arange(len(x),device='cuda')*60
def read():
 a=np.load(P/'rgb.npz')
 orig=[c for c in json.loads((O/'pure/plan.json').read_text()) if (Q/f"{c['index']}.npy").exists()]
 assert np.array_equal(a['train_ids'],[c['id'] for c in orig])
 old=[c for c,b in zip(orig,a['dev']) if not b];val=[c for c,b in zip(orig,a['dev']) if b]
 extra=[c for c in json.loads((H/'extra.json').read_text()) if (P/f"extra/{c['index']}.npy").exists()]
 assert {c['id'] for c in extra}<={c['id'] for c in old}
 assert all(c['actual'] not in ['02','04'] and c['cut'] is None for c in extra)
 cs=old+extra
 print('data',len(old),len(extra),len(val),len(set((c['id'],c['start']) for c in cs)),flush=True)
 x=np.empty((len(cs)+len(val),60,192,112,12),'uint8')
 for i,c in enumerate(cs+val):
  folder=P/'extra' if len(old)<=i<len(cs) else Q
  x[i]=packed(np.load(folder/f"{c['index']}.npy"))
  if i%300==0:print('read',i,flush=True)
 y=np.concatenate([a['y'][~a['dev']],np.stack([truth(c) for c in extra])])
 assert np.isfinite(y).all()
 z=torch.from_numpy(a['x'][~a['dev']]).cuda()
 x=torch.from_numpy(x)
 return x[:len(cs)],torch.from_numpy(y).cuda(),cs,z,x[len(cs):],load('dev')
@torch.no_grad()
def predict(m,x):
 m.eval()
 return torch.cat([encode(m,v.cuda()) for v in x.split(4)])
def objective(q,a,p,r):
 dr=a-six(r);dp=q-p
 return 2*dr.abs().mean()+.9*dp.abs().mean()+.6*dr.diff(dim=1).abs().mean()+8*dp.diff(dim=1).abs().mean()+.42*(normed(q)-normed(p)).abs().mean()+.55*dp[:,:,2].abs().mean()
def quality(d):
 return d['rotation_deg']+50*d['norm_mae']+.02*d['depth_mm']
def save(tag,step,d,m,v=None):
 f=D/tag;f.mkdir(exist_ok=True)
 torch.save(dict(state=m.state_dict(),width=288,layers=6,step=step,dev=d),f/'decoder.pt')
 if v is not None:torch.save(dict(state=v.state_dict(),step=step),f/'encoder.pt')
def mix(vis,dev,steps=3000):
 train=loadset('train')
 m=head();d=score(m,dev);best=quality(d);save('mix',0,d,m)
 print('initial',d)
 lr=torch.tensor(.00001,device='cuda')
 opt=torch.optim.AdamW(m.parameters(),lr=lr,capturable=True,fused=True,weight_decay=.02)
 stat=torch.zeros(1,device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  def sample(ds):return batch(ds,ds[2][torch.randint(len(ds[2]),(32,),device='cuda')])
  z,p,r=sample(train);v,b,c=sample(vis)
  z=F.normalize(z+torch.randn_like(z)*torch.rand(32,1,1,device='cuda')*.12,dim=-1)
  q,a=m(torch.cat([z,v]))
  loss=objective(q,a,torch.cat([p,b]),torch.cat([r,c]))
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  stat.add_(loss.detach())
 log=[]
 for i in range(steps):
  lr.fill_(.000075*min(1,(i+1)/100)*(.1+.9*math.cos(math.pi*i/steps/2)**2))
  if i<12:step()
  else:
   if i==12:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):step()
   g.replay()
  if (i+1)%150==0:
   d=score(m,dev);row=dict(step=i+1,loss=stat.item()/150,dev=d);stat.zero_();log.append(row)
   print('mix',row,flush=True)
   if quality(d)<best:best=quality(d);save('mix',i+1,d,m)
   (D/'mix.json').write_text(json.dumps(log,indent=2))
def main():
 torch.manual_seed(6421)
 x,y,cs,z,val,dev=read()
 v=create('long').eval()
 assert (predict(v,x[:4])-z[:4]).abs().max()<.001
 if 'resume' not in sys.argv:
  pred=torch.cat([z,predict(v,x[len(z):])])
  mix(dataset(pred,y),dev)
  del pred
 torch.cuda.empty_cache()
 from finetune import fit
 fit(v,x,y,cs,val,dev)
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):main()
