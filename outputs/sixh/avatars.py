from common import *
import subprocess,inspect
A=['01','07','08','02','04']
D=P/'avatars';D.mkdir(exist_ok=True)
def prepare():
 sys.path.insert(0,str(H))
 import render,renderer
 stream=render.stream
 bank={}
 for i in range(3):
  for c in manifest(shard('dev',i)):
   if c['id'] not in json.loads((H/'exclude.json').read_text())['dev']:bank.setdefault(c['id'],c)
 cs=list(bank.values())
 jobs=[dict(c,wear=a,black=False,sleeve='0',pants='0') for a in A[:3] for c in cs]
 (D/'jobs.json').write_text(json.dumps(jobs))
 print(len(cs))
 src=(P/'rig.cjs').read_text()
 src=src[:src.index('for(const file')]+'for(const id of '+json.dumps(list(bank))+"){const b=fs.readFileSync('sixh/motion/'+id+'.raw');\n"+src[src.index(' data=new Float32Array(b.buffer'):]
 for a in A:
  (D/a).mkdir(exist_ok=True)
  code=src.replace('rocket/01.glb',f'rocket/{a}.glb').replace('sixh/motion',f'sixh/avatars/{a}').replace(f"readFileSync('sixh/avatars/{a}/","readFileSync('sixh/motion/")
  (D/'make.cjs').write_text(code)
  subprocess.run(['node',str(D/'make.cjs')],check=True,stdout=subprocess.DEVNULL)
 def held(mode):
  builder=(renderer.P/'build.cjs').read_text()
  assert "'rocket/'+k+'.glb'" in builder
  builder=builder.replace("'rocket/'+k+'.glb'","'rocket/'+({'01':'02','07':'04','08':'08'}[k])+'.glb'")
  (renderer.P/'held.cjs').write_text(builder)
  subprocess.run(['node',str(renderer.P/'held.cjs')],check=True)
 try:
  for offset in (0,3):
   if offset:stream.build=held
   def save(i,x):
    path=D/f'{A[offset+i//len(cs)]}_{i%len(cs)}.npy'
    if x is None:path.unlink(missing_ok=True)
    else:np.save(path,x)
   print(stream.render(jobs[:min(3,len(A)-offset)*len(cs)],save,1))
 finally:renderer.build('fast')
def heading(z):
 side=.4*F.normalize(z[:,:,11]-z[:,:,12],dim=-1)+.6*F.normalize(z[:,:,5]-z[:,:,6],dim=-1)
 return torch.atan2(side[...,2],side[...,0])
@torch.no_grad()
def turns(m,x,j,teacher):
 m.eval()
 pred=torch.cat([unpack(*m(a.cuda().float()/127.5-1)[:2],teacher)[0].cpu() for a in x.split(8)])
 err=torch.rad2deg(torch.acos((heading(pred)-heading(j)).cos().clamp(-1,1)))
 return torch.stack([err.mean(1),(err>90).float().mean(1)*100],1).numpy()
def score():
 import cv2,common
 torch.set_num_threads(3)
 jobs=json.loads((D/'jobs.json').read_text())
 n=len(jobs)//3
 ok=[i for i in range(n) if all((D/f'{a}_{i}.npy').exists() for a in A)]
 print('paired',len(ok),n)
 teacher=teacher_init()
 src=inspect.getsource(common.target).replace("P/'motion'","rigpath")
 results={};imgs=[]
 models={name:restore(H/(name+'.pt')).eval() for name in ['best','rgb18_1_end','rgb18_0_end']}
 for k,a in enumerate(A):
  env=dict(vars(common),rigpath=D/a)
  exec(src,env);base.target=env['target']
  cs=[jobs[(k%3)*n+i] for i in ok]
  x=torch.from_numpy(np.stack([np.load(D/f'{a}_{i}.npy') for i in ok]))
  imgs.append(np.vstack([v[10,:,2:-2,:3].numpy() for v in x[:3]]))
  data=[(x,*base.labels(cs),[c['id'] for c in cs])]
  for name,m in models.items():
   met,s,ids=evaluate(m,data,teacher)
   results.setdefault(name,[]).append(np.c_[s,turns(m,x,data[0][1],teacher)])
   print(a,name,met['joint_mm'],met['depth_mm'])
 cv2.imwrite(str(H/'avatars.jpg'),np.hstack(imgs)[:,:,::-1])
 np.savez(D/'results.npz',ids=ids,**results)
 out={}
 for name,v in results.items():
  out[name]={}
  for label,vs in [('seen',v[:3]),('unseen',v[3:])]:
   out[name][label]=dict(zip((cols+' loss yaw_deg over90_pct').split(),np.mean(vs,(0,1)).tolist()))
 diff=(np.array(results['rgb18_1_end'])[3:]-np.array(results['rgb18_0_end'])[3:]).mean(0)
 ci=np.percentile(diff[np.random.default_rng(16).integers(len(ok),size=(5000,len(ok)))].mean(1),[2.5,97.5],axis=0)
 out['pre_minus_random_95pct']=dict(zip((cols+' loss yaw_deg over90_pct').split(),ci.T.tolist()))
 print(out)
 (H/'avatar_metrics.json').write_text(json.dumps(dict(pairs=len(ok),models=out),indent=2))
if __name__=='__main__':
 if 'prepare' in sys.argv:prepare()
 else:score()

