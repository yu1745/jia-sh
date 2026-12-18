"""VMD 0002 -> semantic root labels. Requires numpy only."""
import argparse, hashlib, json, struct, unicodedata
from pathlib import Path
import numpy as np

ROOT = ('全ての親','センター','グルーブ','腰')
LOW, HIGH, CHEST = '下半身','上半身','上半身2'
NAMES = ROOT + (LOW,HIGH,CHEST,'左足IK親','右足IK親')
KEY = struct.Struct('<15sI7f64s')

def read(data):
    if not data.startswith(b'Vocaloid Motion Data 0002') or len(data)<54:
        raise ValueError('Expected VMD 0002')
    count, = struct.unpack_from('<I',data,50)
    if 54+count*KEY.size>len(data):
        raise ValueError('Truncated bone section')
    tracks, end, duplicates = {},0,0
    for i in range(count):
        raw,f,*values,curve = KEY.unpack_from(data,54+i*KEY.size)
        name = unicodedata.normalize('NFKC',raw.split(b'\0')[0].decode('cp932','replace'))
        end = max(end,f)
        if name in NAMES:
            t=tracks.setdefault(name,{})
            duplicates+=int(f in t)
            t[f]=(values,curve[:16])
    if not tracks:
        raise ValueError('No supported body tracks (camera, face or custom rig?)')
    if end>1000000:
        raise ValueError('Over 1 million frames. Check timestamps or split the motion.')
    return tracks,end,duplicates

def unit(q):
    n=np.linalg.norm(q,axis=-1,keepdims=True)
    if np.any(n<1e-10): raise ValueError('Degenerate rotation')
    return q/n

def mix(a,b,w):
    dot=(a*b).sum(-1,keepdims=True)
    b=np.where(dot<0,-b,b)
    theta=np.arccos(np.clip(abs(dot),0,1))
    w=np.asarray(w).reshape(-1,1)
    def coef(s): return s*np.sinc(s*theta/np.pi)
    return unit(coef(1-w)*a+coef(w)*b)

def mul(a,b):
    v,s=a[:,:3],a[:,3:]
    u,t=b[:,:3],b[:,3:]
    return np.column_stack((s*u+t*v+np.cross(v,u),s*t-(v*u).sum(1,keepdims=True)))

def rotate(q,v):
    a=q[:,:3]
    return v+2*np.cross(a,q[:,3:]*v+np.cross(a,v))

def ease(x,curve):
    # Four columns: X, Y, Z, rotation. Rows: x1, y1, x2, y2.
    a,b,c,d=curve.transpose(1,0,2)/127.
    def cubic(t,p,q): return 3*(1-t)*t*((1-t)*p+t*q)+t**3
    lo,hi=0.,1.
    for _ in range(24):
        t=(lo+hi)*.5
        left=cubic(t,a,c)<x
        lo,hi=np.where(left,t,lo),np.where(left,hi,t)
    return np.where((x<=0)|(x>=1),x,cubic((lo+hi)*.5,b,d))

def sample(track,n):
    if not track:
        return np.zeros((n,3)),np.tile([0.,0.,0.,1.],(n,1))
    f=np.array(sorted(track))
    vals=np.array([track[i][0] for i in f],float)
    if not np.isfinite(vals).all(): raise ValueError('Nonfinite keyframe')
    p,q=vals[:,:3],unit(vals[:,3:])
    curves=np.frombuffer(b''.join(track[i][1] for i in f),np.uint8).reshape(-1,4,4)
    if curves.max()>127: raise ValueError('Invalid Bezier coordinate')
    frame=np.arange(n)
    j=np.minimum(np.searchsorted(f,frame),len(f)-1)
    i=np.maximum(j-1,0)
    x=np.clip((frame-f[i])/np.maximum(f[j]-f[i],1),0,1)
    w=ease(x[:,None],curves[j])
    return p[i]+(p[j]-p[i])*w[:,:3],mix(q[i],q[j],w[:,3])

def euler(q):
    # Active rotation Ry(yaw) @ Rx(pitch) @ Rz(roll), native VMD components.
    x,y,z,w=q.T
    pitch=np.arcsin(np.clip(2*(w*x-y*z),-1,1))
    yaw=np.arctan2(2*(x*z+w*y),1-2*(x*x+y*y))
    roll=np.arctan2(2*(x*y+w*z),1-2*(x*x+z*z))
    return np.rad2deg(np.unwrap(np.column_stack((pitch,yaw,roll)),axis=0))

def extract(data,weight=.6):
    if not 0<=weight<=1: raise ValueError('torso must be in [0,1]')
    tracks,end,dupes=read(data)
    n=end+1
    pos,base=sample(None,n)
    for name in ROOT:
        if name in tracks:
            delta,local=sample(tracks[name],n)
            pos+=rotate(base,delta)
            base=unit(mul(base,local))
    pos-=pos[0].copy()
    pelvis=mul(base,sample(tracks.get(LOW),n)[1])
    torso=mul(mul(base,sample(tracks.get(HIGH),n)[1]),sample(tracks.get(CHEST),n)[1])
    has_low=LOW in tracks
    has_high=HIGH in tracks or CHEST in tracks
    alpha=weight if has_low and has_high else float(has_high)
    q=mix(pelvis,torso,alpha)
    q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
    angles=euler(q)
    jump=np.linalg.norm(np.diff(pos,axis=0),axis=1)
    turn=2*np.rad2deg(np.arccos(np.clip((q[1:]*q[:-1]).sum(1),-1,1)))
    info=dict(version='0.2',sha256=hashlib.sha256(data).hexdigest(),frames=n,fps=30,
              tracks={k:len(v) for k,v in tracks.items()},duplicate_keys=dupes,
              torso_requested=weight,torso_effective=alpha,
              missing_translation_chain=not any(k in tracks for k in ROOT),
              near_singular_frames=np.flatnonzero(abs(angles[:,0])>85).tolist(),
              inspect_frames=(1+np.flatnonzero((jump>2)|(turn>45))).tolist(),
              ranges=np.round(np.array([np.c_[pos,angles].min(0),np.c_[pos,angles].max(0)]),3).tolist())
    return dict(position=pos,rotation_xyzw=q,pelvis_xyzw=pelvis,torso_xyzw=torso,
                angles_deg=angles,time_s=np.arange(n)/30),info

def displacement(pos,seconds=30.,fade=2.,fps=30):
    """Subtract a trailing mean padded with the initial pose, then taper the end."""
    pos=np.asarray(pos,dtype=float)-pos[0]
    n=len(pos)
    window=max(1,round(seconds*fps))
    acc=np.vstack((np.zeros((1,3)),pos.cumsum(0)))
    j=np.arange(1,n+1)
    centered=pos-(acc[j]-acc[np.maximum(0,j-window)])/window
    def normalize(x):
        scale=np.max(np.abs(x),axis=0)
        scale=np.where(scale>1e-8,scale,1.)
        return x/scale,scale
    norm,scale=normalize(pos)
    result,cs=normalize(centered)
    # Limit uninterrupted excursions even when the input is a continuous ramp.
    ramp=max(1,min(round(fade*fps),window//3))
    def smooth(u):
        u=np.clip(u,0,1)
        return u*u*(3-2*u)
    frames=np.arange(n)
    for k in range(3):
        x=result[:,k]
        crossing=np.r_[True,x[:-1]*x[1:]<=0]
        anchor=0
        for j in range(1,n):
            if crossing[j]:
                anchor=j if x[j]==0 else j-1
            if j-anchor>=window:
                a,b=max(0,j-ramp),min(n,j+ramp+1)
                x[a:b]*=smooth(abs(frames[a:b]-j)/ramp)
                anchor=j
    tail=max(1,min(round(fade*fps),n-1))
    u=np.clip((n-1-np.arange(n))/tail,0,1)
    result*= (u*u*(3-2*u))[:,None]
    return dict(position_norm=norm,position_scale=scale,position_return=result,return_scale=cs)

def convert(path,out,weight,seconds=30.,fade=2.):
    arrays,info=extract(path.read_bytes(),weight)
    out.mkdir(exist_ok=True,parents=True)
    arrays.update(displacement(arrays['position'],seconds,fade))
    info.update(return_seconds=seconds,fade_seconds=fade,position_scale=arrays['position_scale'].tolist(),return_scale=arrays['return_scale'].tolist())
    table=np.column_stack((np.arange(info['frames']),arrays['time_s'],arrays['position'],arrays['angles_deg']))
    np.savetxt(out/(path.stem+'.csv'),table,delimiter=',',fmt=['%d']+['%.8f']*7,
        header='frame,time_s,x,y,z,pitch_deg,yaw_deg,roll_deg',comments='')
    for mode in ('norm','return'):
        table[:,2:5]=arrays['position_'+mode]
        np.savetxt(out/(path.stem+'.'+mode+'.csv'),table,delimiter=',',fmt=['%d']+['%.8f']*7,
            header='frame,time_s,x_'+mode+',y_'+mode+',z_'+mode+',pitch_deg,yaw_deg,roll_deg',comments='')
    np.savez_compressed(out/(path.stem+'.npz'),**arrays)
    (out/(path.stem+'.json')).write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    print(path.name,info['frames'],'frames, inspect:',len(info['inspect_frames']))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path,help='one VMD or a folder')
    parser.add_argument('-o','--out',type=Path,default=Path('labels'))
    parser.add_argument('--torso',type=float,default=.6,help='torso fraction, 0 to 1')
    parser.add_argument('--return-seconds',type=float,default=30.)
    parser.add_argument('--fade-seconds',type=float,default=2.)
    args=parser.parse_args()
    if not (np.isfinite([args.return_seconds,args.fade_seconds]).all() and args.return_seconds>=2/30 and args.fade_seconds>=1/30):
        parser.error('Invalid return or fade duration')
    files=sorted(p for p in args.input.iterdir() if p.suffix.lower()=='.vmd') if args.input.is_dir() else [args.input]
    if not files: parser.error('No .vmd files')
    errors=0
    for path in files:
        try: convert(path,args.out,args.torso,args.return_seconds,args.fade_seconds)
        except (ValueError,OSError) as exc:
            print('ERROR',path,exc)
            errors+=1
    raise SystemExit(int(errors>0))


def world_foot_ik(get, side, bind=None):
    '''Foot IK is a sibling of the centre chain under the global parent.
    Input and result in VMD units. Bind is the ankle pivot in VMD coordinates.
    Legacy packed clips have no rig ID, so use the canonical Rocketbox pivot.
    '''
    if bind is None:
        bind = np.array([.118 if side=='左' else -.118, .10, .063])/.105
    t, q = get(ROOT[0])
    offset, parent = get(side+'足IK親')
    p, r = get(side+'足IK')
    # The optional IK parent pivots on the floor under its ankle.
    arm = np.array([0., bind[1], 0.])
    local = offset + rotate(parent, p+arm) - arm
    return t + rotate(q, local+bind) - bind, mul(q, mul(parent, r))
