from pathlib import Path
import sys,subprocess
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'semantic_v4'))
from predict import Model,torch,np,forward,combine,convert,names
sys.path.insert(0,str(folder.parents[1]/'checkpoint'))
import reproduce
import reproduce
p=folder.parents[1]/'cache/v4_waist'
with torch.inference_mode():
 enc=reproduce.core()
 for i in np.load(p/'fixed_labels.npz')['rows']:
  feat=reproduce.features_rgb(enc,np.load(p/f'fixed{i}.npy')).cpu()[0]
  print(i,feat.shape)
  np.save(p/f'kfeat{i}.npy',feat.float().numpy().astype('f2'))
