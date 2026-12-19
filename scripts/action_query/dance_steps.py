"""Original eight-count foot phrases, grouped by intended dance vocabulary.

Scores use the lead side as +1. One foot moves per interval, while the
other ankle holds its last world placement. A single direction change
mirrors the entire phrase. No song-specific timing or recorded movements.
"""
import numpy as np
from primitive_steps import _quat, _smooth

_BIG_JP=('knee_chime','heel_flick','kick_and_land')
_BIG_KR=('long_lunge','split_accent','diagonal_cut')
JP=('bell_touch','skip_knees','toe_ribbon','side_collect')+_BIG_JP
KR=('open_groove','offset_weave','quarter_walk','front_rebound')+_BIG_KR
_WORLD=np.array([.105,.105,-.105])

# Lead or follower, landing X and Z in cm from home, extra yaw, swing
# height in cm, added mid-swing forward reach in cm. Per-score placement
# is absolute so that a supporting foot cannot be dragged between beats.
_PHRASES={
    'bell_touch':[
        (1,14,4,10,5,0),(1,0,0,0,5,-4),(-1,-14,4,-10,5,0),(-1,0,0,0,5,-4),
        (1,4,13,-8,6,2),(-1,-4,13,8,6,2),(1,0,0,0,5,-4),(-1,0,0,0,5,-4)],
    'skip_knees':[
        (1,0,0,0,14,10),(-1,0,0,0,11,8),(1,5,6,4,7,5),(1,0,0,0,10,-5),
        (-1,0,0,0,14,10),(1,0,0,0,11,8),(-1,-5,6,-4,7,5),(-1,0,0,0,10,-5)],
    'toe_ribbon':[
        (1,-9,15,-18,4,1),(1,6,12,1,4,3),(1,8,-4,9,6,1),(1,0,0,0,5,-2),
        (-1,9,15,18,4,1),(-1,-6,12,-1,4,3),(-1,-8,-4,-9,6,1),(-1,0,0,0,5,-2)],
    'side_collect':[
        (1,16,0,6,5,0),(-1,21,0,5,6,-3),(-1,0,0,0,4,0),(1,0,0,0,7,5),
        (-1,-16,0,-6,5,0),(1,-21,0,-5,6,-3),(1,0,0,0,4,0),(-1,0,0,0,7,5)],
    'open_groove':[
        (1,12,4,17,5,0),(-1,-12,-4,-17,5,0),(1,-2,6,-8,6,2),(-1,2,-6,8,6,2),
        (-1,-9,6,-11,5,2),(1,9,-6,11,5,2),(-1,0,0,0,5,0),(1,0,0,0,5,0)],
    'offset_weave':[
        (1,-10,14,-20,7,3),(-1,-14,-5,-12,4,1),(1,0,0,0,7,1),(-1,0,0,0,4,0),
        (-1,10,14,20,7,3),(1,14,-5,12,4,1),(-1,0,0,0,7,1),(1,0,0,0,4,0)],
    'quarter_walk':[
        (1,2,7,39,6,1),(-1,2,7,39,5,3),(-1,0,0,0,4,2),(1,0,0,0,5,1),
        (-1,-2,7,-39,6,1),(1,-2,7,-39,5,3),(1,0,0,0,4,2),(-1,0,0,0,5,1)],
    'front_rebound':[
        (1,3,18,6,4,0),(1,1,-6,10,7,0),(-1,-4,-15,-5,5,0),(-1,-1,7,-9,5,0),
        (1,2,12,-10,7,2),(-1,-3,14,8,5,0),(1,0,0,0,5,-4),(-1,0,0,0,5,-2)]
}
_ACCENTS={
    'bell_touch':[1,1,1,1,.75,.75,1,1.5],
    'skip_knees':[1.25,1,.75,1,1.25,1,.75,1],
    'toe_ribbon':[1,.75,1.25,1,1,.75,1.25,1],
    'side_collect':[1,.75,1,1.25,1,.75,1,1.25],
    'open_groove':[.75,1.25,.75,1.25,1,1,.75,1.25],
    'offset_weave':[1,.75,1.25,1,1,.75,1.25,1],
    'quarter_walk':[1,1,1,1,1,1,1,1],
    'front_rebound':[1,1,1,1,1.25,.75,1,1]
}

# Time in counts, lead foot, landing (out, forward), passing arc
# (out, up, forward), fraction held near peak, toe-out, torso heading.
# The second four counts exchange sides. Foot and pelvis clocks differ.
_BIG={
    'knee_chime':[
        (0,1.9,1, 0,0, .03,.381,.13, .20,0,10),
        (2,3,-1, .14,.04, 0,.116,.06, .04,7,0),
        (3,4,-1, 0,0, .01,.136,-.06, .06,0,0)],
    'heel_flick':[
        (0,1,1, .126,.036, 0,.082,.01, .01,8,2),
        (1,2.88,-1, 0,0, .04,.322,-.30, .15,0,-12),
        (3,4,1, 0,0, .025,.093,.025, .02,0,0)],
    'kick_and_land':[
        (0,2,1, .056,.235, .02,.314,.295, .12,6,6),
        (2.35,3.98,1, 0,0, .068,.16,-.056, .07,0,0)],
    'long_lunge':[
        (0,1.37,1, .30,.324, .01,.174,.072, .03,22,18),
        (2.19,4,1, 0,0, .06,.273,.06, .08,0,4)],
    'split_accent':[
        (0,.97,1, .256,.035, 0,.119,.03, .02,13,5),
        (1,1.94,-1, .246,-.035, 0,.096,-.019, .01,15,-9),
        (2.39,3.18,1, 0,0, 0,.135,.043, .01,0,-5),
        (3.19,4,-1, 0,0, 0,.129,.034, .01,0,5)],
    'diagonal_cut':[
        (0,1.97,1, .11,.06, .344,.323,.218, .075,17,14),
        (2,2.96,1, 0,0, 0,.117,-.038, .015,0,0),
        (3,4,-1, 0,0, .015,.16,.054, .05,0,-8)]
}

def _broad(z,rig,op,beats,strength,direction,r):
    n=len(z)
    legs=[]
    for side in ('L','R'):
        a,b,c=[rig.orig[side+name] for name in ('Thigh','Calf','Foot')]
        legs.append(np.linalg.norm(a-b)+np.linalg.norm(b-c))
    length=np.clip(min(legs)/.872,.88,1.04)
    scale=(.39+.61*strength)*length*r.uniform(.952,1.02)
    elevation=scale*r.uniform(.976,1.042)
    pads={s:np.zeros((n,3)) for s in (-1,1)}
    ankles={s:np.zeros((n,3)) for s in (-1,1)}
    twist={s:np.zeros(n) for s in (-1,1)}
    heading=np.zeros(n);weight=np.zeros(n);pulse=np.zeros(n)
    for half,d in enumerate((direction,-direction)):
        for a,b,who,x,f,dx,h,dz,hold,yaw,face in _BIG[op]:
            s=who*d
            i,j=np.rint(np.interp([a+4*half,b+4*half],beats,np.arange(n))).astype(int)
            if j<=i:continue
            t=np.clip((beats-beats[i])/(beats[j]-beats[i]),0,1)
            # Move the planted-foot target only within the swing interval.
            p=_smooth((t-.05)/.90)
            dest=scale*np.array([s*x,0.,f])
            pads[s]+=p[:,None]*(dest-pads[s][i])
            swing=_smooth(np.minimum(t,1.-t)*2./(1.-hold))
            ankles[s]+=swing[:,None]*np.array([s*dx*scale,h*elevation,dz*scale])
            twist[s]+=p*(s*yaw*scale-twist[s][i])
            shift=np.sin(t*np.pi)**2
            weight+=s*shift*(.82 if h>.20 else .41)
            pulse+=shift
            heading+=d*face*scale*shift
    heading+=.5*(twist[1]+twist[-1])
    root=.5*(pads[1]+pads[-1])
    span=.5*(pads[1]-pads[-1])
    root-=weight[:,None]*(span+[.135,0,0])
    root[:,1]=-.035-.018*pulse-.040*np.sin(np.pi*beats/8.)**2
    root[:,1]-=.72*np.linalg.norm(span,axis=1)**2
    if op=='long_lunge':
        hold=np.sin(np.pi*beats/4.)**4
        root[:,1]-=.067*hold*scale
        root+=hold[:,None]*(.15*(pads[1]+pads[-1]))
    z[:,10:13]=root/_WORLD
    for s,k in ((1,53),(-1,80)):
        z[:,k:k+3]=(pads[s]+ankles[s]+[.042*s,0.,0.])/_WORLD
        z[:,k+3:k+7]=_quat(12.*s+twist[s])
        z[:,k-4:k]=_quat(12.*s+.67*heading+.33*twist[s])
    return heading

def apply(z,rig,op,beats,strength,direction,seed):
    """Write Rocketbox world foot controls. Return pelvic yaw in degrees."""
    n=len(z);beats=np.asarray(beats,dtype=float)
    if z.shape!=(n,87) or z.dtype.kind!='f' or n<32:raise ValueError('Expected float [n,87]')
    if op not in JP+KR or direction not in (-1,1) or not .55<=strength<=1:raise ValueError((op,direction,strength))
    if beats.shape!=(n,) or not np.all(np.diff(beats)>0) or not np.allclose(beats[[0,-1]],[0,8]):
        raise ValueError('Expected a strictly increasing eight-count clock')
    r=np.random.default_rng(seed)
    if op in _BIG:return _broad(z,rig,op,beats,strength,direction,r)
    d=direction
    amp=strength*r.uniform(.91,1.03)
    lift=strength*r.uniform(.91,1.05)
    transfer=strength*r.uniform(.058,.083)
    # Quantize only support switches to a shared double-stance frame.
    # In-between motion follows the supplied beat clock, including rubato.
    cuts=np.rint(np.interp(np.r_[0,np.cumsum(_ACCENTS[op])],beats,np.arange(n))).astype(int)
    for k in range(1,8):cuts[k]=np.clip(cuts[k],cuts[k-1]+3,n-1-3*(8-k))
    offsets={s:np.zeros((n,3)) for s in (-1,1)}
    orientations={s:np.zeros(n) for s in (-1,1)}
    shift=np.zeros(n);bounce=np.zeros(n)
    for j,(role,x,f,yaw,h,reach) in enumerate(_PHRASES[op]):
        s=d*role
        a,b=cuts[j:j+2]
        t=np.clip((beats-beats[a])/(beats[b]-beats[a]),0.,1.)
        p=np.clip((t-.05)/.90,0.,1.)
        step=_smooth(p);up=np.sin(np.pi*p)**2
        dest=np.array([d*x,0.,f])*(amp*.01)
        angle=d*yaw*amp
        if op=='quarter_walk':
            foot=rig.orig['LFoot' if s==1 else 'RFoot']+[s*.042,0,0]
            co=np.cos(np.deg2rad(angle));si=np.sin(np.deg2rad(angle))
            dest[0]+=foot[0]*(co-1)+foot[2]*si
            dest[2]+=foot[2]*(co-1)-foot[0]*si
        move=dest-offsets[s][a]
        offsets[s]+=step[:,None]*move
        # Give each swing a little clearance before the ankle travels.
        # Even the smallest gesture lifts the tip of the shoe off the floor.
        clearance=max(.045,.01*h*lift)
        offsets[s][:,1]+=clearance*up*(1.60-.60*up)
        offsets[s][:,2]+=.01*reach*lift*up
        orientations[s]+=step*(angle-orientations[s][a])
        shift-=s*transfer*np.sin(np.pi*t)**2
        bounce+=.022*strength*np.sin(np.pi*t)**2
    heading=.5*(orientations[1]+orientations[-1])
    root=.5*(offsets[1]+offsets[-1])
    root[:,1]=-.035-bounce-.022*strength*np.sin(np.pi*beats/8.)**2
    root[:,0]+=shift*np.cos(np.deg2rad(heading))
    root[:,2]-=shift*np.sin(np.deg2rad(heading))
    z[:,10:13]=root/_WORLD
    for s,k in ((1,53),(-1,80)):
        z[:,k:k+3]=(offsets[s]+[.042*s,0.,0.])/_WORLD
        z[:,k+3:k+7]=_quat(12.*s+orientations[s])
        z[:,k-4:k]=_quat(12.*s+.75*heading+.25*orientations[s])
    return heading

def _audit():
    import json,subprocess
    from roll8_data import g,Renderer,cv2
    from four_data import recipes
    import dance_arms
    from primitive_check import inspect
    out=g.out.parent/'dance'/'steps';out.mkdir(parents=True,exist_ok=True)
    ren=Renderer(indoor=True)
    rng=np.random.default_rng(591031)
    records=[];rows=[]
    def phrase(rig,op,n,d,strength,bend,seed):
        z=np.tile(g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0],(n,1))
        phase=np.linspace(0,1,n)
        beats=8*phase+bend*np.sin(phase*4*np.pi)
        heading=apply(z,rig,op,beats,strength,d,seed)
        assert np.isfinite(z).all() and np.abs(heading[[0,-1]]).max()<1.e-6
        feet=np.stack([z[:,k:k+3]*_WORLD for k in (53,80)],axis=1)
        np.testing.assert_allclose(z[[0,-1],10:13]*_WORLD,np.tile([0,-.035,0],(2,1)),atol=1.e-6)
        np.testing.assert_allclose(feet[[0,-1]],np.tile([[.042,0,0],[-.042,0,0]],(2,1,1)),atol=1.e-6)
        assert np.abs(feet[:,:,1].min(1)).max()<1.e-6
        velocity=np.linalg.norm(np.diff(feet,axis=0),axis=-1)*30
        assert velocity.min(1).max()<1.e-6
        for k in (49,76):
            world=np.rad2deg(-2*np.arctan2(z[:,k+1],z[:,k+3]))
            z[:,k:k+4]=_quat(world-heading)
        z[:,13:17]=_quat(heading);z[:,17:21]=_quat(heading*.75)
        ops=dance_arms.JP if op in JP else dance_arms.KR
        dance_arms.apply(z,rig,ops[seed%len(ops)],beats,.83,d,seed)
        stats=inspect(z,rig)
        actual=feet+np.stack([rig.orig['LFoot'],rig.orig['RFoot']])
        records.append(dict(op=op,n=n,d=d,seed=seed,bend=bend,strength=strength,
                            gap=float(abs(feet[:,0,1]-feet[:,1,1]).max()),
                            span=float(np.linalg.norm(actual[:,0,[0,2]]-actual[:,1,[0,2]],axis=1).max()),
                            max_speed=float(velocity.max()),stats=stats))
        return z
    try:
        cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s','224x384','-r','30','-i','-','-an','-vcodec','libx264','-preset',
             'veryfast','-crf','16','-threads','2','-pix_fmt','yuv420p',str(out/'steps.mp4')]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as video:
            for j,op in enumerate(JP+KR):
                body=('01','03','05','07','08','09','02','04')[j%8]
                rig,_=ren.load(body)
                z=np.concatenate([phrase(rig,op,120,s,1.,.075*s,65+j) for s in [1,-1]])
                cfg=dict(recipes[1238],aim=.88,height=.88,seed=9024+j,offset=0.,
                         distance=3.74,wear=body,theta=(.15,.42,.12,3.38,-.2,.65,-.27,-.8)[j%8],
                         fov=41.,tint=16777215,black=False,pants=0.,sleeve=0.)
                rgb=ren.render(cfg,data=z)
                video.stdin.write(rgb.tobytes())
                row=[]
                for t in (0,7,15,23,30,44,68,85):
                    im=cv2.resize(rgb[t],(109,186))[:,:,::-1].copy()
                    cv2.putText(im,f'{j}.{t}',(3,14),0,.41,(20,245,245),1,cv2.LINE_AA)
                    row.append(im)
                rows.append(np.hstack(row))
            video.stdin.close();assert video.wait()==0
        cv2.imwrite(str(out/'samples.jpg'),np.vstack(rows))
        for j in range(280):
            op=(JP+KR)[j%len(JP+KR)]
            body=str(rng.choice(['01','02','03','04','05','07','08','09']))
            rig,_=ren.load(body)
            phrase(rig,op,int(rng.integers(90,181)),int(rng.choice([-1,1])),float(rng.uniform(.55,1)),float(rng.uniform(-.18,.18)),j)
        (out/'stats.json').write_text(json.dumps(records,indent=2))
        print(len(records),sum(e['n'] for e in records),max(e['max_speed'] for e in records))
    finally:ren.close()

if __name__=='__main__':_audit()
