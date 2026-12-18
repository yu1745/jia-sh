import numpy as np,json,hashlib,sys,base64,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';os.chdir(W)
sys.path.insert(0,str(H.parent))
import vmd6 as v
P=W/'scale10k'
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
        cols.extend([q(s+'肩'),v.mul(q(s+'腕'),q(s+'腕捩')),v.mul(q(s+'ひじ'),q(s+'手捩')),q(s+'手首'),q(s+'足'),*v.world_foot_ik(get,s)])
    return np.column_stack(cols).astype('<f4')

def main():
    sources=json.loads((H.parent/'token_scale/sources.json').read_text())
    sources.update({str(i):[str(i),[]] for i in [1,3,4,5,6,7,8,9,10]})
    for k,(stem,_) in sources.items():
        dest=P/f'{k}.raw'
        if dest.exists():continue
        f=W/'vmdpool'/f'{stem}.vmd' if int(k)>=1000 else H.parent/'samples'/f'{k}.vmd'
        t,end,_=v.read(f.read_bytes())
        a=pack(t,end+1)
        assert np.isfinite(a).all() and a.shape[1]==87
        a.tofile(P/'writing.tmp');(P/'writing.tmp').replace(dest)
        print(k,end+1,flush=True)
    s=(H.parent/'motion/rig.cjs').read_text()
    s=s[:s.index('const all=')]+"""for(const file of fs.readdirSync('scale10k').filter(f=>f.endsWith('.raw'))){
 const id=file.split('.')[0]
 if(fs.existsSync('scale10k/'+id+'.bin'))continue
 const b=fs.readFileSync('scale10k/'+file)
 data=new Float32Array(b.buffer,b.byteOffset,b.byteLength/4)
"""+s[s.index(' const n=data.length/87,out='):]
    s=s.replace("path.resolve(__dirname,'../../work')","process.cwd()").replace("'motion',id+'.bin'","'scale10k',id+'.part'").replace(" console.log(id,n)"," fs.renameSync('scale10k/'+id+'.part','scale10k/'+id+'.bin'); console.log(id,n)")
    (P/'rig.cjs').write_text(s)
    subprocess.run(['node','scale10k/rig.cjs'],check=True)
    rng=np.random.default_rng(1081)
    configs=json.loads((H.parent/'portrait_gpu/jobs.json').read_text())[48:]
    bank=[]
    for k in sources:
        a=np.fromfile(P/f'{k}.bin','f').reshape(-1,17,3)
        root=np.fromfile(P/f'{k}.raw','f').reshape(-1,87)
        assert len(a)==len(root)
        for start in range(int(rng.integers(30)),len(a)-99,30):
            b=root[start:start+100]
            if np.linalg.norm(np.diff(b[:,10:13],axis=0),axis=1).max()>1.4 or abs(b[:,11]).max()>7:continue
            if b[:,[37,38,39,64,65,66]].std(0).max()<.035:continue
            if max(np.linalg.norm(b[:,q:q+3]-b[:,10:13],axis=1).max() for q in [53,80])>17:continue
            bank.append((int(k),start))
    print('motion windows',len(bank),flush=True)
    assert len(bank)>3000
    alljobs=[]
    rigs={k:np.memmap(P/f'{k}.bin','f',mode='r').reshape(-1,17,3) for k in sources}
    for epoch in range(5):
        rng.shuffle(bank)
        for k,start in bank:
            a=rigs[str(k)][start:start+100]
            delta=a[:,11:13].mean((0,1));delta[1]=0
            c=configs[int(rng.integers(len(configs)))].copy()
            co,si=np.cos(c['theta']),np.sin(c['theta'])
            d,h=c['distance'],c['height']
            pitch=np.arctan2(c['aim']-h,d)
            x,y,z=((a-delta)@np.array([[co,0,-si],[0,1,0],[si,0,co]])-[0,h,-d]).transpose(2,0,1)
            Z=z*np.cos(pitch)+y*np.sin(pitch)
            if Z.min()<1:continue
            Y=y*np.cos(pitch)-z*np.sin(pitch)
            offset=(x.min()+x.max())*.5
            R=np.array([.16,.13,.13,.11,.14,.1,.1,.085,.085,.155,.155,.13,.13,.105,.105,.14,.14])
            span=max(2.12,2.15*d*((abs(x-offset)+R)/Z).max()*16/9,2.15*d*((abs(Y)+R)/Z).max())
            if not span<4:continue
            c.update(id=k,start=start,delta=delta.tolist(),offset=float(offset),fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),span=float(span),bgseed=c['seed'],seed=900000+len(alljobs))
            alljobs.append(c)
            if len(alljobs)==11200:break
        if len(alljobs)==11200:break
    assert len(alljobs)==11200
    (P/'plan.tmp').write_text(json.dumps(alljobs))
    (P/'plan.tmp').replace(P/'plan.json')
if __name__=='__main__':main()
