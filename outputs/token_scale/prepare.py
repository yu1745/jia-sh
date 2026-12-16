import numpy as np,json,hashlib,sys,base64,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';os.chdir(W)
sys.path.insert(0,str(H.parent))
import vmd6 as v
P=W/'token_scale'
side=['肩','腕','腕捩','ひじ','手捩','手首','足','足IK']
v.NAMES+=('首','頭')+tuple(s+k for s in '左右' for k in side)
def pack(t,n):
    def get(k):return v.sample(t.get(k),n)
    def q(k):return get(k)[1]
    pos,base=get(None)
    for name in v.ROOT:
        p,r=get(name)
        pos+=v.rotate(base,p)
        base=v.mul(base,r)
    cols=[np.zeros((n,10)),pos,v.mul(base,q(v.LOW)),v.mul(base,q(v.HIGH)),q(v.CHEST),q('首'),q('頭')]
    for s in '左右':
        cols.extend([q(s+'肩'),v.mul(q(s+'腕'),q(s+'腕捩')),v.mul(q(s+'ひじ'),q(s+'手捩')),q(s+'手首'),q(s+'足'),*get(s+'足IK')])
    return np.column_stack(cols).astype('<f4')
rng=np.random.default_rng(907)
def signature(a):
    # Exclude duplicates and trimmed copies sharing a long run of upper-body rotations.
    q=a[:,[17,18,19,37,38,39,64,65,66]]
    keys=set()
    for i in range(0,len(q)-30,5):
        if q[i:i+30].std(0).max()>.03: keys.add(np.round(abs(q[i:i+30:5])*100).astype('i2').tobytes())
    return keys
seen=set();excluded=set()
for k in [1,3,4,5,6,7,8,9,10,11,12,15]:
    raw=(H.parent/f'samples/{k}.vmd').read_bytes()
    excluded.add(hashlib.sha256(raw).digest())
    t,end,_=v.read(raw);seen.update(signature(pack(t,end+1)))
files=sorted(Path('vmdpool').glob('*.npz'));rng.shuffle(files)
clips={};sources={}
for f in files:
    raw=f.with_suffix('.vmd').read_bytes()
    if hashlib.sha256(raw).digest() in excluded:continue
    try:
        t,end,_=v.read(raw)
        if not 900<end<25000 or any(len(t.get(k,{}))<20 for k in ['左腕','右腕','左足IK','右足IK',v.HIGH]):continue
        a=pack(t,end+1)
        if not np.isfinite(a).all():continue
        sig=signature(a)
        if len(sig)<50 or len(sig&seen)>min(8,len(sig)*.05):continue
        starts=[]
        for i in rng.permutation(np.arange(20,len(a)-101,105)):
            b=a[i:i+100]
            if abs(b[:,10:13]).max()>200 or np.linalg.norm(np.diff(b[:,10:13],axis=0),axis=1).max()>1.4 or abs(b[:,11]).max()>7:continue
            if b[:,[37,38,39,64,65,66]].std(0).max()<.05:continue
            if max(np.linalg.norm(b[:,k:k+3]-b[:,10:13],axis=1).max() for k in [53,80])>17:continue
            starts.append(int(i))
            if len(starts)==4:break
        if len(starts)!=4:continue
        z=[]
        for i in starts:
            b=a[i:i+100].copy()
            delta=b[:,10:13].mean(0);delta[1]=0
            for k in [10,53,80]:b[:,k:k+3]-=delta
            z.append(b)
        key=1000+len(sources)
        clips[key]=base64.b64encode(np.concatenate(z).tobytes()).decode()
        sources[key]=[f.stem,starts]
        seen.update(sig)
        if len(sources)%10==0:print('accepted',len(sources),flush=True)
        if len(sources)>=96:break
    except (ValueError,AssertionError) as e:print(f.name,e)
print('total',len(sources),flush=True)
assert sources
(P/'clips.json').write_text(json.dumps(clips))
(H/'sources.json').write_text(json.dumps(sources,indent=1))
s=(H.parent/'motion/rig.cjs').read_text()
s=s[:s.index('const all=')]+"const all=JSON.parse(fs.readFileSync('token_scale/clips.json'))\n"+s[s.index('for(const [id,value]'):]
s=s.replace("path.resolve(__dirname,'../../work')","process.cwd()").replace("'motion',id","'token_scale',id")
(P/'rig.cjs').write_text(s)
subprocess.run(['node','token_scale/rig.cjs'],check=True)
