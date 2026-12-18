from pathlib import Path
import sys,subprocess
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'semantic_v4'))
from predict import Model,torch,np,forward,combine,convert,names
sys.path.insert(0,str(folder.parents[1]/'checkpoint'))
import reproduce
import json
sys.path.insert(0,str(folder.parent/'temporal_v5/native'))
from native_gl import Renderer
p=folder.parents[1]/'cache/v4_waist/aug'
cs=json.loads((folder/'kpop_plan.json').read_text())
rows=[q['i'] for q in json.loads((folder/'augment/qc.json').read_text()) if q['safe']]
assert len(set(rows))==len(rows)==21
ren=Renderer(indoor=True)
with torch.inference_mode():
 enc=reproduce.core()
 for i in rows:
  rgb=ren.render(cs[i],data=np.load(p/f'{i}.npz')['a'][2].copy())
  feat=reproduce.features_rgb(enc,rgb).cpu()[0].float().numpy().astype('f2')
  assert feat.shape==(60,84,768) and np.isfinite(feat).all()
  np.save(p/f'strong{i}.npy',feat)
  print(i,feat.shape)
