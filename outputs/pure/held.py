import render8 as r
from render8 import R,Q,W,json,np
import subprocess
def held(mode):
 r.new=False
 r.build(mode)
 f=r.renderer.P/'pure.cjs'
 s=f.read_text().replace("'rocket/'+k+'.glb'","'rocket/'+({'01':'02','07':'04','08':'08'}[k])+'.glb'")
 (f.parent/'pure_held.cjs').write_text(s)
 subprocess.run(['node',str(f.parent/'pure_held.cjs')],check=True)
if __name__=='__main__':
 test=json.loads((R.parent/'distill/full.json').read_text())
 dest=Q/'held';dest.mkdir(exist_ok=True)
 group=[]
 for i,c in enumerate(test):
  for j,(slot,a) in enumerate(zip(['01','07'],['02','04'])):
   group.append(dict(c,seed=6100000+3*i+j,wear=slot,actual=a,sleeve='0',pants='0',black=False))
 r.env['build']=held
 def save(i,x):
  c=group[i]
  if x is not None:np.save(dest/f"{c['id']}_{c['actual']}.npy",x)
 print(r.env['render'](group,save,2))
 print('out',len(list(dest.glob('*.npy'))))
