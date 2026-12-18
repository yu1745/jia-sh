from dual_cache import *
y=labels(data)[test]
ids=data['ids'][test]
un,inv=np.unique(ids,return_inverse=True)
weights=np.random.default_rng(42).multinomial(len(un),np.ones(len(un))/len(un),size=2000)[:,inv]
def wrap(x):return (x+180)%360-180
def diff(d,mask):
 num=weights@((d*mask).sum(1));den=weights@mask.sum(1)
 return np.round(np.percentile(num/den.clip(1),[2.5,97.5]),4)
print('motions',len(un))
for name in ['control','vit2','vit4','synth','base']:
 z=torch.load(dest/f'{name}_pred.pt',map_location='cpu',weights_only=True)[:159]
 a=decode(z,torch.tensor(mix));p=torch.atan2(a[:,:,5],a[:,:,6]).rad2deg().numpy()
 err=abs(wrap(p-y[:,:,39]));hip=abs(z.numpy()[:,:,13]-y[:,:,13])
 act=abs(y[:,:,13])>=.35
 if name=='control':old=err;oldhip=hip
 print(name,diff(err-old,np.ones_like(err)),diff(hip-oldhip,act))
