"""Original eight-beat, chest-relative paired arm phrases for Rocketbox."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

_JP_EXTRA=('sun_relay','ribbon_loop','star_burst','bell_lift')
_KR_EXTRA=('hip_gate','single_whip','wide_recoil','offset_freeze')
# At standard tempo these include their own offbeats. Do not double again.
FAST=_JP_EXTRA+_KR_EXTRA
JP=('cheek_frame','diagonal_pop','cheer_switch','heart_arch','sky_wave')+_JP_EXTRA
KR=('snap_release','head_hook','chest_slice','unfold')+_KR_EXTRA

# Wrist coordinates for the left arm, in metres relative to the midpoint
# of the shoulders. The last three values guide the hand beyond the wrist.
# Opposite arm poses mirror the lateral dimension only.
POSE={
 'ready':(.307,-.417,.157,.1,-1,.3),
 'low':(.476,-.315,.153,.8,-.7,.3),
 'side':(.640,.005,.143,1,.1,.1),
 'diag':(.511,.315,.135,.7,.85,.1),
 'high':(.340,.446,.113,.2,1,.1),
 'flag':(.212,.440,.135,-.3,1,.12),
 'heart':(.154,.350,.165,-.98,-.25,.04),
 'round':(.222,.325,.180,-.6,.72,.16),
 'cheek':(.155,.028,.218,.04,1,.02),
 'ear':(.236,.114,.187,-.1,1,.22),
 'spark':(.343,.112,.200,.54,.91,.2),
 'beat':(.312,-.113,.284,.36,.91,.3),
 'front':(.208,.007,.476,.14,.13,1),
 'press':(.202,-.158,.443,.08,-.42,1),
 'fold':(.120,-.132,.247,-.62,.75,.2),
 'hip':(.230,-.331,.172,-.46,-1,.13),
 'cut':(-.118,-.048,.302,-1,.03,.24),
 'bar':(.065,.004,.301,-.81,.12,.43),
 'elbow':(.365,-.048,.245,-.03,.86,.54),
 'edge':(.448,.207,.142,.08,1,.16),
 'crown':(.155,.239,.205,-.87,.36,.1),
 'reach':(.040,.268,.335,-.45,.78,.28),
 'flare':(.582,.175,.132,.95,.34,.15),
 'hang':(.367,-.493,.158,.03,-1,.12),
 'veil':(.098,-.466,.264,-.24,-1,.20),
 'brush':(.034,-.392,.284,-.65,-.63,.19),
 'scoop':(.411,-.235,.322,.18,.62,.75),
 'arc':(.604,.010,.204,.85,.35,.30),
 'palm':(.205,.050,.432,.2,.86,.48),
 'up':(.319,.454,.120,.07,1,.20),
 'lap':(.180,-.462,.264,-.38,-1,.26),
 'out':(.498,-.266,.193,.92,-.38,.22),
}

# Each accent names the leading and following wrists. Additional offbeats
# distinguish a held frame, a rebound and a cut from a repeating sinusoid.
PHRASES={
 'cheek_frame':[(1,'cheek','beat'),(2,'cheek','cheek'),(2.65,'spark','ear'),
                (3.3,'cheek','cheek'),(4,'ear','spark'),(5,'beat','cheek'),
                (6,'cheek','cheek'),(6.7,'spark','spark'),(7.25,'beat','beat')],
 'diagonal_pop':[(.7,'beat','hip'),(1.5,'diag','low'),(2.25,'high','hip'),
                 (3,'beat','beat'),(4,'low','diag'),(4.75,'hip','high'),
                 (5.5,'beat','beat'),(6.4,'diag','diag'),(7.1,'side','side')],
 'cheer_switch':[(1,'elbow','beat'),(2,'flare','front'),(3,'elbow','beat'),
                 (4,'beat','elbow'),(5,'front','flare'),(6,'beat','elbow'),
                 (7,'front','front')],
 'heart_arch':[(1,'low','low'),(2,'side','side'),(3,'round','round'),
               (3.75,'heart','heart'),(4.6,'heart','heart'),(5.3,'round','round'),
               (6,'heart','heart'),(7,'flare','flare')],
 'sky_wave':[(1,'side','side'),(2,'high','high'),(2.9,'diag','flag'),
             (3.9,'flag','diag'),(4.85,'diag','flag'),(5.8,'flag','diag'),
             (6.4,'high','high'),(7.25,'side','side')],
 'snap_release':[(.9,'fold','fold'),(1.55,'front','press'),(2,'front','press'),
                 (2.65,'elbow','elbow'),(3.45,'press','front'),(4,'press','front'),
                 (4.75,'fold','fold'),(5.55,'side','flare'),(6.35,'side','flare'),
                 (7.2,'beat','beat')],
 'head_hook':[(1,'elbow','hip'),(2,'crown','hip'),(3,'round','low'),
              (3.7,'ear','beat'),(4.55,'beat','ear'),(5.4,'hip','crown'),
              (6.3,'low','round'),(7.1,'hip','elbow')],
 'chest_slice':[(.9,'elbow','hip'),(1.7,'cut','low'),(2.3,'bar','hip'),
                (3.05,'side','beat'),(4,'beat','elbow'),(4.85,'low','cut'),
                (5.45,'hip','bar'),(6.35,'beat','side'),(7.15,'fold','fold')],
 'unfold':[(.85,'fold','hip'),(1.65,'elbow','fold'),(2.65,'side','elbow'),
           (3.5,'flare','side'),(4.5,'side','flare'),(5.35,'elbow','side'),
           (6.3,'fold','elbow'),(7.15,'hip','fold')],
 # Fast arcs use intermediate outward poses so the elbow bends around the
 # body instead of folding through it on the path from the hip to the crown.
 'sun_relay':[(.48,'arc','hang'),(1.,'up','hang'),(1.48,'diag','lap'),
              (2.,'scoop','lap'),(2.52,'veil','hang'),(3.,'lap','arc'),
              (3.58,'hang','up'),(4.14,'hang','diag'),(4.69,'veil','scoop'),
              (5.13,'lap','veil'),(5.67,'arc','arc'),(6.26,'up','up'),
              (6.97,'flare','flare'),(7.52,'out','out')],
 'ribbon_loop':[(.52,'scoop','lap'),(1.03,'ear','hang'),(1.62,'diag','lap'),
                (2.12,'side','veil'),(2.67,'low','lap'),(3.12,'veil','out'),
                (3.7,'hang','diag'),(4.26,'lap','high'),(4.81,'veil','ear'),
                (5.36,'lap','scoop'),(5.9,'out','veil'),(6.5,'flare','lap'),
                (7.02,'palm','hang'),(7.53,'beat','lap')],
 'star_burst':[(.53,'veil','veil'),(1.,'scoop','scoop'),(1.57,'diag','diag'),
               (2.08,'high','high'),(2.64,'side','side'),(3.24,'lap','lap'),
               (3.95,'veil','veil'),(4.48,'beat','beat'),(5.,'flare','flare'),
               (5.74,'up','up'),(6.24,'ear','ear'),(6.85,'scoop','scoop'),
               (7.36,'lap','lap')],
 'bell_lift':[(.62,'veil','veil'),(1.26,'spark','spark'),(1.85,'up','low'),
              (2.43,'arc','veil'),(2.97,'hang','lap'),(3.55,'out','arc'),
              (4.11,'hip','up'),(4.66,'lap','edge'),(5.25,'veil','lap'),
              (5.92,'cheek','cheek'),(6.43,'spark','spark'),
              (7.,'diag','diag'),(7.51,'out','out')],
 'hip_gate':[(.6,'veil','veil'),(1.20,'veil','veil'),(1.79,'scoop','scoop'),
             (2.28,'flare','flare'),(2.86,'side','side'),(3.46,'brush','out'),
             (4.04,'lap','lap'),(4.56,'out','brush'),(5.15,'lap','lap'),
             (5.8,'fold','fold'),(6.42,'diag','diag'),(7.03,'arc','arc'),
             (7.62,'veil','veil')],
 'single_whip':[(.52,'arc','veil'),(1.,'up','lap'),(1.5,'high','lap'),
                (2.03,'palm','veil'),(2.50,'lap','hang'),(3.,'lap','hang'),
                (3.6,'flare','lap'),(4.08,'up','lap'),(4.59,'ear','veil'),
                (5.08,'brush','hang'),(5.69,'hang','veil'),(6.22,'hang','arc'),
                (6.76,'lap','diag'),(7.28,'lap','press')],
 'wide_recoil':[(.5,'scoop','scoop'),(1.02,'diag','flare'),(1.52,'side','side'),
                (2.05,'fold','fold'),(2.56,'veil','veil'),(3.1,'lap','lap'),
                (3.77,'arc','arc'),(4.26,'flare','diag'),(4.92,'fold','fold'),
                (5.40,'veil','veil'),(6.,'press','press'),(6.55,'side','side'),
                (7.06,'side','side'),(7.60,'lap','lap')],
 'offset_freeze':[(.64,'brush','low'),(1.18,'lap','hang'),(1.82,'low','arc'),
                  (2.36,'hang','up'),(2.92,'veil','high'),(3.55,'low','cut'),
                  (4.12,'veil','lap'),(4.64,'lap','veil'),(5.20,'palm','hang'),
                  (5.80,'up','lap'),(6.35,'flare','lap'),(7.,'bar','out'),
                  (7.56,'lap','veil')],
}
_FLIP=np.array([-1.,-1.,1.,1.])

def _len(v):
    return np.linalg.norm(v,axis=-1,keepdims=True)

def _unit(v):
    return v/np.maximum(_len(v),1e-10)

def _arc(a,b):
    a,b=np.broadcast_arrays(_unit(a),_unit(b))
    return Rotation.from_quat(np.c_[np.cross(a,b),1+(a*b).sum(1)])

def _curve(op,idx,t,strength,rng):
    stops=PHRASES[op]
    timing=np.array([0.,*[p[0] for p in stops],8.])
    timing[1:-1]+=rng.uniform(-.045,.045,len(stops))
    values=np.array([POSE['ready'],*[POSE[p[idx]] for p in stops],POSE['ready']])
    # Reduce the gesture's outward extension more than its overall height.
    values[1:-1,:3]+=rng.uniform(-.009,.009,(len(stops),3))
    values[1:-1,0]=.177+(values[1:-1,0]-.177)*(.65+.35*strength)
    values[1:-1,1]=-.035+(values[1:-1,1]+.035)*(.82+.18*strength)
    values[1:-1,2]=.16+(values[1:-1,2]-.16)*(.82+.18*strength)
    # Constant guards impose zero incoming and outgoing velocity at the join.
    curve=PchipInterpolator(np.r_[-1,timing,9],np.vstack([values[0],values,values[-1]]))
    return curve(t)

def apply(z,rig,op,beats,strength,direction,seed):
    """Write only L/R shoulder, upper arm, forearm and wrist local rotations."""
    t=np.asarray(beats,float)
    if t.shape!=(len(z),) or t[0]!=0 or t[-1]!=8 or not np.all(np.diff(t)>0):
        raise ValueError('beats must increase from 0 to 8 inclusively')
    if direction not in (-1,1) or not .55<=strength<=1:raise ValueError('bad arm controls')
    rng=np.random.default_rng(seed)
    clock=np.linspace(0,8,257)
    tracks=[_curve(op,i,clock,strength,rng) for i in [1,2]]
    for side,s,k in [('L',1,33),('R',-1,60)]:
        p=tracks[int(s!=direction)]
        o=rig.orig
        upper=o[side+'Forearm']-o[side+'UpperArm']
        lower=o[side+'Hand']-o[side+'Forearm']
        a,b=float(np.linalg.norm(upper)),float(np.linalg.norm(lower))
        target=(p[:,:3]-[.172,0,0])*[s,1,1]*(a+b)/.493
        ray=_unit(target)
        d=np.clip(_len(target),.395*(a+b),.978*(a+b))
        h=(a*a+d*d-b*b)/(2*d)
        pole=np.array([s,-.63,-.50])
        axis=_unit(pole-ray*(ray@pole)[:,None])
        elbow=ray*h+axis*np.sqrt(np.maximum(0.,a*a-h*h))
        fore=ray*d-elbow
        rest=np.array([s*.814,-.581,0])
        shoulder=Rotation.from_euler('z',s*.38*np.maximum(0.,p[:,1:2]))
        arm=_arc(rest,elbow)
        lower=_arc(elbow,fore)*arm
        # A sine response removes the unstable axis of a 180-degree wrist cue.
        turn=np.cross(_unit(fore),_unit(p[:,3:]*[s,1,1]))*np.deg2rad(38)
        wrist=lower.inv()*Rotation.from_rotvec(turn)*lower
        for i,r in enumerate([shoulder,shoulder.inv()*arm,arm.inv()*lower,wrist]):
            q=r.as_quat()*_FLIP
            q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1.,1.))[:,None]
            smooth=gaussian_filter1d(q,5.9 if i==2 else 4.9,axis=0,mode='nearest')
            gain=np.minimum(1,np.minimum(clock,8-clock)/.4)[:,None]
            smooth=q+gain*(smooth-q)
            z[:,k+4*i:k+4*i+4]=_unit(PchipInterpolator(clock,smooth)(t))

def _audit():
    from roll8_data import g,Renderer,cv2
    from four_data import recipes
    from primitive_steps import apply as legs
    from primitive_check import segment_distance
    from natural import scale_rig
    import json
    out=g.root/'artifacts/action_query/dance/arms'
    out.mkdir(exist_ok=True,parents=True)
    rows=[];pics=[]
    ren=Renderer(indoor=True)
    try:
        for i,op in enumerate(JP+KR):
            body=['01','03','05','07','08','09'][i%6]
            r0,items=ren.load(body)
            for j in range(12):
                rng=np.random.default_rng(i*100+j)
                rig,_=scale_rig(r0,*rng.uniform([.91,.94,.9],[1.09,1.06,1.1])) if j else (r0,None)
                n=int(rng.integers(108,186)) if j else 240
                t=np.linspace(0,8,n)
                beats=t+rng.uniform(-.06,.06)*np.sin(2*np.pi*t) if j else t
                beats[-1]=8
                z=np.tile(g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0],(n,1))
                step=['side_step','toe_tap','knee_lift','weight_shift','open_close','diagonal_tap'][j%6]
                moves=[dict(op=step,start=0,end=n,strength=.67,cycles=2,direction=1,seed=i*31+j)]
                legs(z,rig,moves)
                phase=beats*np.pi
                z[:,13:17]=Rotation.from_euler('YZ',np.c_[17*np.sin(.5*phase),11*np.sin(phase)],degrees=True).as_quat()*_FLIP
                z[:,17:21]=Rotation.from_euler('YXZ',np.c_[13*np.cos(.5*phase),6+5*np.sin(phase),6*np.sin(.5*phase)],degrees=True).as_quat()*_FLIP
                old=z.copy()
                apply(z,rig,op,beats,.55+.45*rng.random() if j else 1.,(-1)**j,100*i+j)
                arms=np.r_[33:49,60:76]
                old[:,arms]=z[:,arms]
                assert np.array_equal(old,z) and np.isfinite(z).all() and np.allclose(z[0,arms],z[-1,arms])
                q=z[:,arms].reshape(n,-1,4)
                speed=np.rad2deg(2*np.arccos(np.clip(abs((q[:-1]*q[1:]).sum(-1)),0,1)))
                mats=rig.matrices(z).transpose(0,1,3,2)
                def pos(k):
                    m=mats[:,next(idx for key,idx in rig.joint_ids.items() if rig.names[key]==k)]
                    return m[:,:3,:3]@rig.orig[k]+m[:,:3,3]
                wrist=np.stack([pos(s+'Hand') for s in 'LR'],1)
                shoulders=np.stack([pos(s+'UpperArm') for s in 'LR'],1)
                rotation=mats[:,next(idx for key,idx in rig.joint_ids.items() if rig.names[key]=='Spine2'),:3,:3]
                local=(wrist-shoulders)@rotation
                p90=float(np.percentile(np.linalg.norm(local[4:]-local[:-4],axis=2)*7.5,90))
                low=float(np.percentile((wrist-shoulders)[:,:,1],10))
                torso=segment_distance(wrist,pos('Pelvis')[:,None],pos('Neck')[:,None]).min()
                leg=min(segment_distance(wrist,pos(s+'Thigh')[:,None],pos(s+'Calf')[:,None]).min() for s in 'LR')
                separation=np.linalg.norm(wrist[:,0]-wrist[:,1],axis=1).min()
                rows.append(dict(op=op,trial=j,step=step,speed=float(speed.max()),joint=int(np.unravel_index(speed.argmax(),speed.shape)[1]),
                                 torso=float(torso),leg=float(leg),separation=float(separation),low=low,p90=p90,frames=n))
                if j==0:
                    c=dict(recipes[1238],aim=.89,height=.89,distance=3.35,theta=.15,fov=41.,
                           seed=268+i,wear=body,offset=0.,black=False,pants=0.,sleeve=0.,tint=16777215)
                    rgb=ren.render(c,data=z)
                    pics.append(np.hstack([cv2.resize(rgb[int(round(b*239/8))],(108,185))[:,:,::-1] for b in (1,2,3,4,5,6,7)]))
    finally:ren.close()
    (out/'stats.json').write_text(json.dumps(rows,indent=2))
    cv2.imwrite(str(out/'samples.jpg'),np.vstack(pics))
    for k in ('speed','torso','leg','separation'):
        print(k,sorted(rows,key=lambda a:a[k],reverse=k=='speed')[0])

if __name__=='__main__':_audit()
