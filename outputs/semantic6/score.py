"""Offline semantic six-axis seed scorer. No learning or six-axis regression."""
import argparse, csv, json, os, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

H=Path(__file__).resolve().parent
O=H.parent
W=O.parent/'work'
sys.path.insert(0,str(O/'attributes'))
from extract import pose

def config(path=H/'seeds.json'):
    return json.loads(Path(path).read_text(encoding='utf8'))

def source(src, avatar='01'):
    if str(src).isdigit():
        k=int(src)
        f=(W/'sixh/motion' if k>=10000 else W/'scale10k')/str(k)
        if avatar=='01':
            j=np.fromfile(f.with_suffix('.bin'),'<f4').reshape(-1,17,3)
        else:
            j=pose(np.fromfile(f.with_suffix('.raw'),'<f4').reshape(-1,87),avatar)
    else:
        f=Path(src).resolve()
        cwd=Path.cwd()
        sys.path.insert(0,str(O/'scale10k'))
        try:
            from prepare import pack,v
        finally:
            os.chdir(cwd)
        tracks,end,_=v.read(f.read_bytes())
        j=pose(pack(tracks,end+1),avatar)
    return j.astype(float)*[1,1,-1]

def smoothstep(x,a,b):
    v=np.clip((x-a)/(b-a),0,1)
    return v*v*(3-2*v)

def dot(x,y):
    return np.sum(x*y,axis=-1)

def norm(x):
    return np.linalg.norm(x,axis=-1)

def angle(x,y):
    return np.degrees(np.arctan2(norm(np.cross(x,y)),dot(x,y)))

def heading(line):
    valid=np.hypot(line[:,0],line[:,2])>.12*norm(line)
    if not valid.any(): raise ValueError('No usable left/right landmarks')
    phase=np.unwrap(np.arctan2(-line[valid,2],line[valid,0]))
    return np.interp(np.arange(len(line)),np.flatnonzero(valid),phase)

def detect(j, cfg, fps=30):
    """Y-up, Z towards observer, X towards dancer left when facing front. One contiguous clip."""
    j=np.asarray(j,float)
    if j.shape[1:]!=(17,3) or not len(j) or not np.isfinite(j).all() or fps<=0:
        raise ValueError('Need finite contiguous [T,17,3] samples and positive fps')
    def avg(a,s):return gaussian_filter1d(a,fps*s,axis=0,mode='nearest')
    def radius(s):return 2*round(s*fps)+1
    def lag(x,s):
        d=round(fps*s)
        return x[np.clip(np.arange(len(x))+d,0,len(x)-1)]
    def ramp(k,v):return smoothstep(v,*cfg['detectors'][k])
    def signed(k,v):return np.sign(v)*ramp(k,np.abs(v))
    j=avg(j,.028)
    arms,knees,feet=j[:,5:7],j[:,13:15],j[:,15:17]
    hips=j[:,11:13]
    c,h=arms.mean(1),hips.mean(1)
    leg=np.median(norm(knees-hips)+norm(feet-knees))
    trunk=np.median(norm(c-h))
    if min(trunk,leg)<1e-6: raise ValueError('Degenerate skeleton')
    yaw=avg(heading(hips[:,0]-hips[:,1]),.052)
    sy=heading(arms[:,0]-arms[:,1])
    twist=np.degrees(np.arctan2(np.sin(sy-yaw),np.cos(sy-yaw)))
    # Local axes move with the hips. Forward and left project to world X/Y later.
    left=np.column_stack([np.cos(yaw),np.zeros(len(j)),-np.sin(yaw)])
    front=np.column_stack([np.sin(yaw),np.zeros(len(j)),np.cos(yaw)])
    lean=np.degrees(np.arcsin(np.clip(dot(c-h,left)/trunk,-1,1)))
    # Rig-specific bind tilt, so standing still does not trigger a bow.
    bend=np.degrees(np.arctan2(dot(c-h,front),(c-h)[:,1]))-cfg.get('rest_bend_deg',-7.5)
    turn=np.degrees(lag(yaw,.28)-lag(yaw,-.28))
    turning=signed('turn',turn)
    upright=1-smoothstep(np.abs(bend),27,65)
    # Compare excursions in a short two-sided window. Use foot support to suppress travel.
    fixed=feet.mean(1)
    foot_motion=norm(lag(fixed,.13)-lag(fixed,-.13))/leg
    planted=1-smoothstep(foot_motion,.035,.28)
    def offset(p,axis):
        return dot(p-avg(p,.48),axis)/leg
    cx,hx=offset(c,left),offset(h,left)
    footx=offset(fixed,left)
    power_c=np.abs(cx-footx)
    power_h=np.abs(hx-footx)
    hip_share=smoothstep(power_h-power_c,.004,.065)*planted
    side=signed('chest_side',lean)
    chest=side*(1-hip_share)*(.72+.28*planted)*upright
    hip=signed('hip_side',hx-footx)*(.30+.70*hip_share)*planted*upright
    # Outstretched wrist contributes only if the torso follows the same side.
    arm_len=np.maximum(norm(j[:,7:9]-arms)+norm(j[:,9:11]-j[:,7:9]),1e-6)
    reach=(dot(j[:,9]-arms[:,0],left)/arm_len[:,0]+dot(j[:,10]-arms[:,1],left)/arm_len[:,1])
    extension=signed('side_reach',reach)*smoothstep(abs(lean),4,15)*(lean*reach>0)*upright*planted
    # Suppress duplicate drive when a reach is also a chest excursion.
    chest*=1-.65*np.abs(extension)
    knee=angle(knees-hips,feet-knees).min(1)
    height=(h[:,1]-feet[:,:,1].min(1))/leg
    squat=np.sqrt(ramp('squat_knee',knee)*ramp('squat_height',1-height))
    # Forward chest impulse relative to the hips, with lifted sternum/back extension.
    upper=j[:,3]-j[:,4]
    back=np.degrees(np.arctan2(-dot(upper,front),upper[:,1]))-cfg.get('rest_upper_deg',18.)
    lower=j[:,4]-h
    low_pitch=np.degrees(np.arctan2(dot(lower,front),lower[:,1]))-cfg['rest_lower_deg']
    curvature=low_pitch+back
    pulse=curvature-avg(curvature,.40)
    puff=ramp('chest_front',curvature)*(.35+.65*smoothstep(pulse,0,9))*upright
    puff*=1-smoothstep(np.abs(twist),30,65)
    # Both feet must rise along with pelvis. A high knee alone never counts as a jump.
    low=feet[:,:,1].min(1)
    floor=minimum_filter1d(low,radius(.53),mode='nearest')
    lift=(low-floor)/leg
    rise=(h[:,1]-avg(h[:,1],.38))/leg
    jump=ramp('jump_height',lift)*smoothstep(rise,.018,.14)
    air=maximum_filter1d(jump,radius(.16),mode='nearest')
    travel=dot(lag(h,.25)-lag(h,-.25),left)/leg
    hop=signed('jump_side',travel)*air*(1-abs(turning))
    # Avoid Euler jumps: twist has no reliable sign when opposing axes line up.
    torsion=signed('twist',twist)*(1-smoothstep(abs(twist),100,163))*(1-.65*abs(turning))
    scores=dict(chest_side=chest,side_reach=extension,hip_side=hip,
        squat=squat,bend=ramp('bend',bend)*(1-.55*puff),arch=ramp('arch',-bend),
        chest_front=puff,twist=torsion,jump=jump,jump_side=hop,turn=turning)
    cues=dict(lean=lean,bend=bend,knee=knee,twist=twist,turn=turn,
              chest_dx=cx-footx,hip_dx=hx-footx,support=planted,lift=lift,reach=reach,pulse=pulse)
    return scores,np.degrees(yaw),cues

def combine(scores,heading_deg,cfg,fps=30,overrides=()):
    names=list(cfg['rules'])
    x=np.stack([scores[name] for name in names],axis=1)
    for rec in overrides:
        i,j=rec['frames']
        value=float(rec['value'])
        name=rec['rule']
        minimum=-1 if ' / ' in cfg['rules'][name]['label'] else 0
        if not (0<=i<j<=len(x) and minimum<=value<=1): raise ValueError('Invalid annotation')
        if name=='turn': raise ValueError('Turn is a diagnostic. Base yaw comes from the hips.')
        x[i:j,names.index(rec['rule'])]=value
    if cfg['smoothing_s']>0:
        x=gaussian_filter1d(x,cfg['smoothing_s']*fps,axis=0,mode='nearest')
    mix=np.array([cfg['rules'][k]['mix'] for k in names],float)
    v=x@mix
    a=np.radians(heading_deg)
    # Local movement -> fixed ROS frame. Preserve continuous turns rather than wrapping at 180.
    v[:,0],v[:,1]=v[:,0]*np.cos(a)-v[:,1]*np.sin(a),v[:,0]*np.sin(a)+v[:,1]*np.cos(a)
    v[:,5]+=heading_deg
    for i,limit in enumerate(cfg['limits']):
        if limit is not None:v[:,i]=np.clip(v[:,i],-limit,limit)
    return x,v

def score(j,cfg,fps=30,overrides=()):
    scores,heading_deg,cues=detect(j,cfg,fps)
    x,v=combine(scores,heading_deg,cfg,fps,overrides)
    assert np.isfinite(v).all() and np.isfinite(x).all()
    return dict(axes=v,strength=x,auto=np.stack([scores[n] for n in cfg['rules']],1),
                heading=heading_deg,names=np.array(list(cfg['rules'])),
                cues=np.column_stack(list(cues.values())),cue_names=np.array(list(cues)),fps=float(fps))

def save(path,r,cfg):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path.with_suffix('.npz'),**r,config=json.dumps(cfg,ensure_ascii=False))
    with path.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as f:
        out=csv.writer(f)
        out.writerow(['frame','seconds','x','y','z','roll_deg','pitch_deg','yaw_deg','base_yaw_deg',*r['names'],*r['cue_names']])
        for i,row in enumerate(np.column_stack([r['axes'],r['heading'],r['strength'],r['cues']])):
            out.writerow([i,round(i/r['fps'],5),*row.round(6)])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',help='VMD path or cached motion ID')
    p.add_argument('--avatar',default='01')
    p.add_argument('--seeds',type=Path,default=H/'seeds.json')
    p.add_argument('--annotations',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cfg=config(a.seeds)
    edits=json.loads(a.annotations.read_text(encoding='utf8')) if a.annotations else []
    result=score(source(a.source,a.avatar),cfg,overrides=edits)
    save(a.out,result,cfg)
    print(len(result['axes']),'frames')
