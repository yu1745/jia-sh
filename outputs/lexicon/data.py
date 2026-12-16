from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
from scipy.spatial.transform import Rotation
H=Path(__file__).resolve().parent;O=H.parent;W=O.parent/'work';P=W/'lexicon'
sys.path.insert(0,str(O))
import vmd6 as v
def prepare():
 rows=json.loads((O/'sixh/sources.json').read_text())
 exclude=json.loads((O/'sixh/exclude.json').read_text())
 stems=json.loads((O/'token_scale/sources.json').read_text())
 for f in sorted((W/'scale10k').glob('*.bin')):
  i=int(f.stem)
  path=W/'vmdpool'/(stems[str(i)][0]+'.vmd') if i>=1000 else O/f'samples/{i}.vmd'
  rows.append(dict(id=i,role='train',file=str(path)))
 seen=set();report=[];stats=collections.Counter()
 for role in ['train','dev','test']:
  xs=[];ids=[]
  for row in rows:
   if row['role']!=role:continue
   i=row['id']
   if i in exclude.get(role,[]):stats['overlap']+=1;continue
   folder=W/('sixh/motion' if i>=10000 else 'scale10k')
   f=folder/f'{i}.bin'
   h=hashlib.sha256(f.read_bytes()).hexdigest()
   if h in seen:stats['duplicate']+=1;continue
   seen.add(h)
   j=np.fromfile(f,'f').reshape(-1,17,3)
   a=np.fromfile(f.with_suffix('.raw'),'f').reshape(-1,87)
   raw=Path(row['file']).read_bytes()
   keys=np.frombuffer(raw,dtype='S15,V96',count=int.from_bytes(raw[50:54],'little'),offset=54)['f0']
   names={key.split(b'\0')[0] for key in set(keys.tolist())}
   def has(k):return k.encode('cp932') in names
   high=has(v.HIGH) or has(v.CHEST)
   alpha=.6 if has(v.LOW) and high else float(high)
   q=v.mix(v.unit(a[:,13:17].astype(float)),v.unit(v.mul(a[:,17:21].astype(float),a[:,21:25].astype(float))),alpha)
   R=Rotation.from_quat(q).as_matrix()
   pos=a[:,10:13]*.105
   if i in [1,10000,10001]:
    truth,_=v.extract(raw)
    print('check',i,np.max(abs(R-Rotation.from_quat(truth['rotation_xyzw']).as_matrix())),np.max(abs((pos-pos[0])-truth['position']*.105)))
    assert np.allclose(R,Rotation.from_quat(truth['rotation_xyzw']).as_matrix(),atol=2e-5)
   x=np.column_stack([j.reshape(len(a),51),pos,R.reshape(len(a),9)]).astype('f')
   x=x[:len(x)//120*120].reshape(-1,120,63)
   valid=np.isfinite(x).all((1,2))&(np.linalg.norm(np.diff(x[:,:,51:54],axis=1),axis=-1).max(1)<.15)
   valid&=(x[:,:,0:51].std(1).max(1)>.01)
   stats['bad_windows']+=int((~valid).sum())
   if not valid.any():stats['empty']+=1;continue
   xs.append(x[valid]);ids.extend([[i,int(k*120)] for k in np.flatnonzero(valid)])
   report.append(dict(id=i,role=role,clips=int(valid.sum()),hash=h))
  np.save(P/(role+'.npy'),np.concatenate(xs));np.save(P/(role+'_ids.npy'),np.asarray(ids))
  print(role,len(xs),len(ids))
 (H/'split.json').write_text(json.dumps(report,indent=1));print(stats)
if __name__=='__main__':prepare()

