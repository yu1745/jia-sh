from restart_labels import *
import subprocess,base64
ys=np.load(D/'labels.npz')
def examples():
 y=ys['strength'][:53];strong=(y>=.35).sum(1)
 rng=np.random.default_rng(551)
 take=np.r_[np.argsort(-strong)[:3],rng.choice(np.flatnonzero((strong>0)&(strong<np.sort(strong)[-3])),3,replace=False),rng.choice(np.flatnonzero(strong==0),2,replace=False)]
 assert np.all(ids[:159].reshape(3,53)==ids[:53])
 return np.concatenate([take+53*j for j in range(3)])
def render():
 sys.path[:0]=[str(H.parent/'factorial_v5'),str(H.parent/'temporal_v5/native')]
 from dataset import recipes
 from native_gl import Renderer
 ren=Renderer(indoor=False)
 for i in examples():
  path=C/f'test{i}.mp4'
  if path.exists():continue
  x=ren.render(recipes[ix[i]])
  subprocess.run(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','224x384','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],input=x.tobytes(),check=True)
  print(i,ids[i],flush=True)
 ren.close()
def make():
 seeds=[11,23,37]
 def avg(f):return np.stack([np.load(f/f'336_{s}.npy') for s in seeds]).mean(0)
 def short(v):return np.round(v.astype(float),4).tolist()
 models={'交错 20 基线':avg(D/'A_strength')}
 if (D/'B_strength/336_37.json').exists():models['连续 20 基线']=avg(D/'B_strength')
 info=json.loads((D/'summary.json').read_text())
 names={'plain':'统一选点对照','weighted':'加权回归','open':'无中心偏置','track':'局部时序','dual':'局部时序 + 方向'}
 if len(info['dev_selection'])==5:
  best=max(info['dev_selection'],key=info['dev_selection'].get)[2:]
  for k,key in names.items():
   v=np.stack([np.load(D/f'B_{k}/{s}.npz')['test'] for s in seeds]).mean(0)
   if v.ndim==3:direction=v[...,1];v=v[...,0]
   models[key+(' · 开发集选中' if k==best else '')]=v
  if (D/'direction.json').exists() and json.loads((D/'direction.json').read_text())['choice']=='B_phase':
   direction=np.mean([np.load(D/f'B_phase/{s}.npz')['test'] for s in seeds],axis=0)
 else:direction=None
 clips=[]
 for i in examples():
  a={k:short(v[i]) for k,v in models.items()}
  clips.append(dict(id=int(ids[i]),v=base64.b64encode((C/f'test{i}.mp4').read_bytes()).decode(),goal=short(ys['strength'][i]),sign=short(ys['phase'][i]),pred=a,dir=short(direction[i]) if direction is not None else None))
 html=(H/'restart_view.html').read_text(encoding='utf-8-sig').replace('/*DATA*/null',json.dumps(clips,ensure_ascii=False))
 if (D/'direction.json').exists() and json.loads((D/'direction.json').read_text())['choice']=='B_phase':html=html.replace('双输出模型','独立方向模型')
 (D/'review.html').write_text(html,encoding='utf8')
if __name__=='__main__':
 if '--render' in sys.argv:render()
 else:make()
