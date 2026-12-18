import sys,json,base64,struct
from pathlib import Path
sys.path.insert(0,'../outputs')
import vmd6 as v
import numpy as np
out=Path('../outputs')
def enc(b): return base64.b64encode(b).decode()
b=Path('Xbot.glb').read_bytes()
length=struct.unpack_from('<I',b,12)[0]
g=json.loads(b[20:20+length])
print(g['nodes'][69],g['scenes'])
g.pop('animations',None)
h=json.dumps(g).encode()
h+=b' '*(-len(h)%4)
b=struct.pack('<4sIIII',b'glTF',2,len(b)+len(h)-length,len(h),0x4e4f534a)+h+b[20+length:]
Path('model.txt').write_text(enc(b))
side=['肩','腕','腕捩','ひじ','手捩','手首','足','足IK']
v.NAMES+=('首','頭')+tuple(s+k for s in '左右' for k in side)
clips={}
for num in [1,3,12]:
 t,end,_=v.read((out/f'samples/{num}.vmd').read_bytes())
 a=np.load(out/f'labels/{num}.npz')
 n=end+1
 def get(k):return v.sample(t.get(k),n)
 def q(k):return get(k)[1]
 pos,base=get(None)
 for name in v.ROOT:
    p,r=get(name)
    pos+=v.rotate(base,p)
    base=v.mul(base,r)
 assert np.allclose(pos-pos[0],a['position'])
 cols=[a['position'],a['rotation_xyzw'],a['angles_deg'],pos,v.mul(base,q(v.LOW)),v.mul(base,q(v.HIGH)),q(v.CHEST),q('首'),q('頭')]
 for s in '左右':
    cols.extend([q(s+'肩'),v.mul(q(s+'腕'),q(s+'腕捩')),v.mul(q(s+'ひじ'),q(s+'手捩')),q(s+'手首'),q(s+'足'),*v.world_foot_ik(get,s)])
 data=np.column_stack(cols).astype('<f4')
 print(num,data.shape)
 clips[num]=enc(data.tobytes())
Path('clips.txt').write_text(json.dumps(clips))
