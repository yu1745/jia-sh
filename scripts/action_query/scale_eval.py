"""Paired, fixed evaluations. Test scores are never used to checkpoint."""
from scale_fit import read,torch,np,cache,out,old,pred,GridRoll,sys,json,seeds,families
def evaluate(p,y,v,c,group):
 e=np.abs(p-y);mag=np.abs(y);active=mag>=5
 r={}
 for k,m in [('mae',v>=0),('front',v<60),('side',(v>=60)&(v<120)),('back',v>=120),('crop',c),('full',~c),('neutral',mag<=1),('strong',mag>=12),('fast',abs(np.gradient(y,axis=1))>=2)]:
  if m.any():r[k]=round(float(e[m].mean()),4)
 r['direction']=round(float((p[active]*y[active]>0).mean()*100),3)
 r['gain']=round(float(np.sum(p*y)/np.sum(y*y)),4)
 r['neutral_fp']=round(float((abs(p[mag<=1])>=5).mean()*100),3)
 if group!='legacy':
  for j,k in enumerate(families):
   mask=(np.arange(len(p))//2)%3==j
   r[k]=round(float(e[mask].mean()),4)
 return r

def at(tag,seed):
 if tag=='A':return old/f'grid{seed}.pt'
 letter,_,checkpoint=tag.partition('_')
 return out/letter/(str(seed)+(f'_{checkpoint}' if checkpoint else '')+'.pt')

@torch.inference_mode()
def ensemble(tag,x):
 results=[]
 for seed in seeds:
  m=GridRoll()
  m.load_state_dict(torch.load(at(tag,seed),weights_only=True,map_location='cpu'))
  m.cuda()
  results.append(pred(m,x).cpu().numpy()*25)
 return np.stack(results)

def run(tags):
 cases={'legacy':[cache/f'base{i}.npz' for i in range(128,144)]}
 if (cache/'s1055.npz').exists():
  for k,key in [('unseen','p'),('seen','s')]:
   cases[k]=[cache/f'{key}{i}.npz' for i in range(1008,1056)]
 scores={};saves={};effects={}
 for name,files in cases.items():
  x,yy,view,b,c=read(files,'cuda')
  y=yy.cpu().numpy()*25
  v=view.cpu().numpy()
  if name!='seen':assert set(b)=={'02','04'}
  else:
   assert not {'02','04'}&set(b)
   np.testing.assert_allclose(saves['unseen_y'],y,atol=.01)
   np.testing.assert_allclose(saves['unseen_view'],v,atol=.01)
   assert np.array_equal(saves['unseen_crop'],c)
  saves.update({name+'_y':y,name+'_crop':c,name+'_view':v})
  table=scores[name]={};errors={}
  for tag in tags:
   arr=ensemble(tag,x)
   p=arr.mean(0)
   if name=='legacy' and tag=='A':
    np.testing.assert_allclose(p,np.load(old/'grid.npy'),atol=.03)
   saves[name+'_'+tag]=p
   row=table[tag]=evaluate(p,y,v,c,name)
   row['seeds']=np.round(abs(arr-y).mean((1,2)),4).tolist()
   errors[tag]=abs(p-y).reshape(-1,2,240).mean((1,2))
   print(name,tag,'MAE',row['mae'],'gain',row['gain'],'dir',row['direction'],flush=True)
  ci=effects[name]={}
  for first,second in [('A','B'),('B_best600','B'),('B','C'),('C','D_best3000'),('D_best3000','D'),('A','D'),('B','D'),('C','D')]:
   if first not in errors or second not in errors:continue
   delta=errors[first]-errors[second]
   samples=np.random.default_rng(33497).choice(delta,(10000,len(delta))).mean(1)
   ci[first+'-'+second]=[round(float(a),4) for a in [delta.mean(),*np.percentile(samples,[2.5,97.5])]]
 suffix='' if 'D' in tags else '_interim'
 np.savez(out/f'predictions{suffix}.npz',**saves)
 (out/f'metrics{suffix}.json').write_text(json.dumps(dict(metrics=scores,reductions=effects),indent=2))
if __name__=='__main__':
 torch.set_num_threads(3)
 run(sys.argv[1:] or ['A','B_best600','B','C','D_best3000','D'])
