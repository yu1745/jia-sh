"""Create motion descriptors for a single VMD, canonical mocap NPZ, or the project split."""
import argparse, json, os, subprocess, sys, unicodedata
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from attributes import extract, SMPL22

HERE=Path(__file__).resolve().parent
O=HERE.parent
W=O.parent/'work'
CACHE=W/'attributes_v1'

def relative(raw,tracks):
    def r(i):
        # Reflect the VMD depth axis, matching the rig's quaternion convention.
        return Rotation.from_quat(raw[:,i:i+4]*[-1,-1,1,1]).as_matrix()
    waist=head=None
    if '下半身' in tracks and ('上半身' in tracks or '上半身2' in tracks):
        waist=r(13).transpose(0,2,1)@r(17)@r(21)
    if '首' in tracks or '頭' in tracks:
        head=r(25)@r(29)
    return dict(waist=waist,head=head)

def canonical(j):
    return j[:,5:17]*np.array([1.,1.,-1.])

def pose(raw,avatar='01'):
    p=subprocess.run(['node',str(O/'motion/rig.cjs'),'--stdio',avatar],
                     input=raw.astype('<f4',copy=False).tobytes(),stdout=subprocess.PIPE,check=True)
    return np.frombuffer(p.stdout,'<f4').reshape(len(raw),17,3)

def vmd(path,avatar):
    # Legacy packer sets cwd to work on import. Do not change the caller's cwd.
    cwd=Path.cwd()
    sys.path.insert(0,str(O/'scale10k'))
    try:
        from prepare import pack,v
    finally:
        os.chdir(cwd)
    tracks,end,_=v.read(path.read_bytes())
    raw=pack(tracks,end+1)
    return extract(canonical(pose(raw,avatar)),30,**relative(raw,tracks))

def mocap(path):
    with np.load(path,allow_pickle=False) as a:
        j=a['joints']
        if j.shape[1]==22: j=j[:,SMPL22]
        return extract(j,float(a['fps']),**{k:a[k] for k in ('waist','head','frame') if k in a})

def paths():
    sources={x['id']:Path(x['file']) for x in json.loads((O/'sixh/sources.json').read_text())}
    sources.update({int(k):W/'vmdpool'/(value[0]+'.vmd') for k,value in
                    json.loads((O/'token_scale/sources.json').read_text()).items()})
    return sources

def tracknames(f):
    b=f.read_bytes()
    keys=np.frombuffer(b,dtype='S15,V96',count=int.from_bytes(b[50:54],'little'),offset=54)['f0']
    return {unicodedata.normalize('NFKC',s.split(b'\0')[0].decode('cp932','replace')) for s in set(keys.tolist())}

def batch():
    CACHE.mkdir(exist_ok=True,parents=True)
    sources=paths()
    manifest=[]
    for role in ['train','dev','test']:
        ids=np.load(W/'lexicon'/(role+'_ids.npy'))
        for k in np.unique(ids[:,0]):
            f=(W/'sixh/motion' if k>=10000 else W/'scale10k')/str(k)
            j=np.memmap(f.with_suffix('.bin'),'<f4','r').reshape(-1,17,3)
            raw=np.memmap(f.with_suffix('.raw'),'<f4','r').reshape(len(j),87)
            frame=(ids[ids[:,0]==k,1,None]+np.arange(120)).ravel()
            tracks=tracknames(sources.get(k,O/f'samples/{k}.vmd'))
            out=extract(canonical(j[frame]),30,frame=frame,**relative(raw[frame],tracks))
            np.savez(CACHE/f'{k}.npz',**out)
            mask=out['valid'].mean(0)
            manifest.append(dict(id=int(k),role=role,frames=len(frame),waist=bool('下半身' in tracks and
                ('上半身' in tracks or '上半身2' in tracks)),head=bool('首' in tracks or '頭' in tracks),
                foot_ik=[s+'足IK' in tracks for s in '左右'],min_coverage=float(mask[out['groups']!='relative'].min())))
            if len(manifest)%150==0: print('complete',len(manifest),flush=True)
    (CACHE/'index.json').write_text(json.dumps(manifest,indent=1))
    print(len(manifest),sum(r['frames'] for r in manifest),out['state'].shape[1])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--batch',action='store_true')
    mode.add_argument('--input',type=Path)
    p.add_argument('--avatar',default='01')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.batch: batch()
    else:
        if not args.output or args.output.suffix.lower()!='.npz' or args.input.resolve()==args.output.resolve():
            p.error('Choose an output .npz distinct from input')
        out=vmd(args.input,args.avatar) if args.input.suffix.lower()=='.vmd' else mocap(args.input)
        args.output.parent.mkdir(exist_ok=True,parents=True)
        np.savez(args.output,**out)
        print(args.output,out['state'].shape)
