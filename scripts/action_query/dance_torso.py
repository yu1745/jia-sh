"""Original eight-beat dance phrases. Positive shift is anatomical left.

Outputs are additive metre or degree controls in the body's frame. All
phrases start and end at rest. The partner (direction=-1) is mirrored.
"""
import numpy as np

KR = ('slow_hip_sway', 'quick_hip_hits', 'hip_circle', 'chest_hip_isolation',
      'body_wave', 'squat_twist', 'hip_drop_freeze', 'hip_figure_eight',
      'chest_pop_recoil', 'counter_rib_lock', 'shoulder_lookback',
      'forward_hinge_sweep', 'low_rebound_twist')
JP = ('cute_bounce', 'weight_exchange', 'nod_and_tip', 'double_spring',
      'side_peek', 'cheer_sway', 'still_hip_ribbon', 'peek_over_shoulder',
      'bow_then_reach', 'spring_turn')

_UNITS = ('descent','shift','roll','twist','pitch','lean','chest','nod','look',
          'pelvis_pitch','chest_pitch','surge')


def _smooth(x):
    v = np.clip(x, 0., 1.)
    return (v*v*v)*(10+v*(-15+6*v))


def curves(op,beats,strength,direction,seed):
    """Sample an eight-beat score at the supplied strictly increasing beat times."""
    t = np.asarray(beats, dtype=float)
    if (t.ndim!=1 or t.size<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0)
            or not np.allclose(t[[0,-1]],[0,8],atol=1.e-6,rtol=0.)):
        raise ValueError('beats must increase from 0 to 8')
    if op not in KR+JP or not 0 <= strength <= 1 or direction not in (-1,1):
        raise ValueError((op,strength,direction))
    r=np.random.default_rng(seed)
    # A monotone beat warp adds swing without moving the bar boundaries.
    b=t+r.uniform(-.046,.046)*np.sin(np.pi*t)
    lag=r.uniform(.12,.29)
    def wave(period,delay=0.):
        return np.sin((2*np.pi/period)*(b-delay))
    def gate(a,h,k,d):
        return _smooth((b-a)/(h-a))*_smooth((d-b)/(d-k))
    def pulse(period,delay=0.):
        return .5-.5*np.cos((2*np.pi/period)*(b-delay))
    def hit(x):
        return x*(1.35-.35*x*x)
    slow=wave(4);fast=wave(2);down=pulse(1)
    p={}
    if op=='slow_hip_sway':
        p.update(shift=.094*slow,roll=21.5*hit(wave(4,lag)),twist=11*wave(4,.91),
                 descent=.035+.018*wave(2,.1),lean=-6*slow,chest=-8*wave(4,.72),
                 look=-8*wave(4,.64),surge=.021*wave(2,.32),pelvis_pitch=5*fast)
    elif op=='quick_hip_hits':
        snap=hit(wave(2,.085))
        echo=.78+.22*wave(4,-.54)
        p.update(shift=.073*fast,roll=21*snap*echo,twist=13*wave(2,-.18),
                 lean=-6*wave(2,lag),descent=.032+.046*down,
                 chest=-11*wave(2,-.14),nod=4*pulse(2),pelvis_pitch=5*wave(2,lag))
    elif op=='hip_circle':
        side=wave(4)
        along=wave(4,-1)
        p.update(shift=.092*side,surge=.088*along,roll=18*wave(4,lag),
                 twist=-11*wave(4,-.75),descent=.047+.033*wave(4,-.8),
                 lean=-6*side,pitch=-6*along,chest=9*wave(4,-.75),
                 pelvis_pitch=-12*along,chest_pitch=5*wave(4,-.72))
    elif op=='chest_hip_isolation':
        # The hips reply after the shoulders have settled.
        first=gate(0,.39,1.58,2.14)+gate(4,4.42,5.63,6.14)
        second=gate(1.84,2.39,3.55,4.11)+gate(5.8,6.42,7.56,8)
        x=hit(fast)
        p.update(roll=19.5*second*x,twist=21*second*x,shift=.082*second*x,
                 chest=24*(first-.8*second)*x,lean=(14*first-6*second)*x,
                 look=-11*first*fast,descent=.036+.028*down,
                 chest_pitch=8*first*wave(2,lag),surge=.024*second*wave(2,.4))
    elif op=='body_wave':
        # Head -> sternum -> belt -> knee, with a final reverse ripple.
        rev=gate(4,4.9,8,9)
        def ripple(d):
            return (1-rev)*wave(3,d)+rev*wave(3,-d)
        p.update(nod=-11*ripple(0),chest_pitch=-12*ripple(.34),
                 pitch=9+16*ripple(.46),pelvis_pitch=13*ripple(.9),
                 surge=.094*ripple(.78),descent=.093+.082*ripple(1.26),
                 shift=.036*slow,lean=5*wave(4,lag),roll=7*wave(4,.3),twist=8*slow)
    elif op=='squat_twist':
        low=gate(.1,1.68,6.19,7.87)
        p.update(descent=low*(.275+.067*down),shift=.065*slow,
                 pitch=low*(13.+4.*wave(2,.15)),roll=(8+9*low)*wave(2,.12),
                 twist=(10+16*low)*hit(fast),chest=-22*fast,
                 pelvis_pitch=low*wave(2,.48)*8,lean=-7*wave(2,lag),nod=-5*low,
                 surge=-.042*low)
    elif op=='hip_drop_freeze':
        k=gate(.1,.94,2.03,2.55)-gate(2.4,3.08,3.7,4.3)
        k+=gate(4.14,4.93,5.36,5.96)-gate(5.87,6.57,7.35,8)
        p.update(shift=.09*k,roll=22*k,lean=-8*k,twist=17*k,
                 chest=-13*k,descent=.04+.092*k*k,look=9*k,
                 pelvis_pitch=8*k*k,surge=-.037*k*k)
    elif op=='hip_figure_eight':
        p.update(shift=.09*slow,surge=.068*fast,twist=21*wave(4,.62),
                 roll=19.5*wave(4,lag),lean=-7*slow,chest=-17*wave(4,.58),
                 pelvis_pitch=-9*fast,descent=.047+.04*wave(2,.28),
                 chest_pitch=6*wave(2,.12))
    elif op=='chest_pop_recoil':
        pop=wave(2,.1)*(.64+.36*down)
        p.update(shift=.036*slow,roll=5*slow,twist=-6*fast,
                 pitch=-8*pop,chest_pitch=-17*pop,pelvis_pitch=9*pop,
                 surge=-.049*pop,lean=5*wave(4,.5),nod=9*wave(2,lag),
                 descent=.04+.04*down,chest=13*fast)
    elif op=='cute_bounce':
        p.update(descent=.092*down,shift=.046*fast,roll=10*wave(2,lag),
                 lean=7*fast,nod=10*pulse(1,.125),pitch=6*down,look=-11*fast,
                 chest=8*wave(2,.28),pelvis_pitch=-4*down)
    elif op=='weight_exchange':
        x=hit(slow)
        p.update(shift=.096*x,roll=16*wave(4,lag),lean=12*x,twist=9*wave(4,.6),
                 descent=.026+.056*pulse(2,.1),look=14*wave(4,-.37),
                 nod=7*pulse(2,-.26),chest=-8*wave(4,.33))
    elif op=='nod_and_tip':
        tip=gate(0,.8,2.85,3.95)-gate(4,4.8,6.85,8)
        p.update(nod=15*pulse(1,.09)-4,look=-18*tip,lean=16*tip,
                 shift=-.056*tip,roll=-8*tip,twist=-6*tip,chest=9*tip,
                 pitch=5+4*wave(2,.38),descent=.04*down)
    elif op=='double_spring':
        double=.72*pulse(1)+.28*pulse(2,.11)
        p.update(descent=.137*double,shift=.062*slow,roll=13*wave(4,.22),
                 lean=-7*slow,nod=-7*wave(1,lag),pitch=8*double,
                 chest=11*wave(4,-.45),surge=.029*wave(1,.1))
    elif op=='side_peek':
        step=gate(.25,1.13,2.64,3.61)-gate(4.21,5.21,6.47,7.73)
        p.update(shift=.063*step,roll=6*step,lean=15*step,look=22*step,
                 twist=10*step,chest=9*step,pitch=11*step**2,
                 descent=.047*step**2+.031*pulse(2),nod=9*pulse(2,.08))
    elif op=='cheer_sway':
        p.update(shift=.069*fast,roll=16*wave(2,.15),lean=-9*wave(2,.11),
                 nod=6*down,twist=13*fast,chest=-11*wave(2,.1),
                 look=-18*slow,pitch=6*pulse(2),descent=.05*pulse(1,.2))
    elif op=='counter_rib_lock':
        # Left and right accents followed by two short counter-rotations.
        hold=gate(.1,.91,1.79,2.52)-gate(2.31,3.12,3.98,4.76)
        hold+=gate(4.7,5.4,5.75,6.37)-gate(6.26,6.96,7.23,7.95)
        p.update(shift=.071*hold,roll=17*hold,twist=24*hold,chest=-43*hold,
                 lean=-11*hold,look=-13*hold,pelvis_pitch=-5*hold**2,
                 descent=.047+.067*pulse(2,.18),pitch=6*hold**2,chest_pitch=-5*fast)
    elif op=='shoulder_lookback':
        # Lead with the eyes; unwind the shoulders before returning to neutral.
        def glance(d):
            return gate(.17+d,1.22+d,2.45+d,3.4+d)-gate(4.1+d,5.18+d,6.46+d,7.54+d)
        side=glance(.36)
        p.update(twist=26*side,chest=40*glance(.21),look=32*glance(0),
                 roll=9*side,lean=-7*side,shift=.075*side,descent=.104*side**2,
                 nod=-8*side**2,pitch=9*side**2,chest_pitch=-8*side**2)
    elif op=='forward_hinge_sweep':
        fold=gate(.07,1.48,2.82,3.98)+gate(4.13,5.23,6.98,7.96)
        turn=hit(wave(4,.03))
        p.update(pitch=49*fold,pelvis_pitch=37*fold,chest_pitch=5*fold,
                 chest=-33*turn,twist=16*turn,roll=11*turn,shift=.072*turn,
                 lean=-5*turn,look=-12*turn,nod=-13*fold,
                 descent=.158*fold+.052*pulse(2),surge=-.069*fold)
    elif op=='low_rebound_twist':
        drop=gate(.2,1.55,2.34,3.58)+gate(4.03,5.21,6.18,7.27)
        push=hit(wave(4,-.23))
        p.update(descent=.33*drop+.039*pulse(1),twist=21*push,chest=-39*push,
                 shift=.058*push,roll=15*wave(4,.07),lean=-8*push,
                 pitch=23*drop,pelvis_pitch=9*drop,nod=-7*drop,
                 chest_pitch=-9*wave(4,.9),surge=-.038*drop)
    elif op=='still_hip_ribbon':
        # Stable pelvis control. Rib and head turns alone must not trigger hip tilt.
        sweep=hit(wave(4,-.16))
        p.update(chest=39*sweep,lean=-13*slow,look=17*wave(4,-.41),
                 nod=10*pulse(2),pitch=6*pulse(2),chest_pitch=6*fast)
    elif op=='peek_over_shoulder':
        side=gate(.25,1.17,2.66,3.74)-gate(4.14,5.02,6.7,7.68)
        p.update(shift=.076*side,roll=-10*side,twist=19*side,
                 chest=35*side,look=29*side,lean=12*side,
                 pitch=10*side**2,descent=.095*side**2+.047*down,
                 nod=11*pulse(1,.02)-4)
    elif op=='bow_then_reach':
        bow=gate(.16,1.45,2.28,3.58)+gate(4.21,5.52,6.52,7.49)
        swivel=hit(wave(4,.3))
        p.update(pitch=46*bow,pelvis_pitch=35*bow,chest_pitch=6*bow,
                 nod=12*wave(4,-.44),shift=.03*swivel,twist=-9*swivel,
                 chest=32*swivel,look=10*swivel,lean=6*swivel,
                 descent=.131*bow+.03*down,surge=-.058*bow)
    elif op=='spring_turn':
        low=gate(.22,1.4,1.93,2.79)+gate(4.13,5.18,5.84,6.91)
        side=hit(wave(4,.18))
        p.update(shift=.067*side,roll=14*side,twist=17*side,chest=-37*side,
                 lean=-12*side,look=-16*side,nod=9*wave(2,.14),
                 pitch=16*low,pelvis_pitch=6*low,surge=-.032*low,
                 descent=.275*low+.08*down)
    edge=_smooth(np.minimum(t,8-t)/.62)
    edge[[0,-1]]=0.
    signed={'shift','roll','twist','lean','chest','look'}
    out={}
    for key in _UNITS:
        gain=strength*r.uniform(.845,1.)*(direction if key in signed else 1)
        out[key]=np.asarray(gain*edge*p.get(key,0.),float)
    return out


def _audit():
    """Render a fixed-foot torso study. Other dance layers belong in the integrator."""
    import json,subprocess
    import cv2
    from dance_compare import descriptors, NAMES
    from primitive_stream import (BODIES,FLIP,LIMITS,Rotation,arms,event,g,
                                  support_limit,inspect,measure)
    from natural import Renderer
    from four_data import recipes
    dest=g.out.parent/'dance'/'torso'
    dest.mkdir(parents=True,exist_ok=True)
    stats=[]
    rng=np.random.default_rng(3492)
    # Deep hinge and counter-rotation intentionally extend the generic oscillator ranges.
    limits={**LIMITS,'chest':43,'pitch':49,'pelvis_pitch':37,'chest_pitch':18,'surge':.10}
    mirror={'shift','roll','twist','lean','chest','look'}
    for op in KR+JP:
        m=dict(op=op,peak=0.,speed=0.)
        for j in range(72):
            n=int(rng.integers(90,181))
            b=np.linspace(0,8,n)
            strength=1 if j<12 else rng.uniform(.55,1.)
            l,r=[curves(op,b,strength,sign,j) for sign in [1,-1]]
            assert set(l)==set(limits)
            for key,track in l.items():
                assert (track.shape==(n,) and np.isfinite(track).all()
                        and max(abs(track))<=limits[key] and not track[[0,-1]].any())
                assert np.array_equal(track*(-1 if key in mirror else 1),r[key])
            m['peak']=max(m['peak'],float(max(abs(l['roll']))))
            m['speed']=max(m['speed'],float(max(abs(np.diff(l['roll'])))))
        stats.append(m)
    (dest/'curves.json').write_text(json.dumps(stats,indent=2))
    n=120
    b=np.linspace(0,8,n)
    def build(u,rig):
        z=np.zeros((n,87),'f')
        for k in [13,17,21,25,29,33,37,41,45,49,56,60,64,68,72,76,83]:
            z[:,k+3]=1
        z[:,10]=u['shift']/.105
        z[:,11]=(-.074-u['descent'])/.105
        z[:,12]=-u['surge']/.105
        z[:,53]=.08/.105
        z[:,80]=-.08/.105
        def put(k,*values):
            z[:,k:k+4]=Rotation.from_euler('YXZ',np.column_stack(values),degrees=True).as_quat()*FLIP
        zero=np.zeros(n)
        put(13,u['twist'],u['pelvis_pitch'],u['roll'])
        put(17,u['twist']+.57*u['chest'],u['pitch']*.78,u['lean']*.7)
        put(21,.43*u['chest'],u['pitch']*.22+u['chest_pitch'],u['lean']*.3)
        put(25,u['look']*.65,u['nod']-.37*u['pitch'],-.23*u['lean'])
        put(29,u['look']*.35,zero,zero)
        hip=Rotation.from_quat(z[:,13:17]*FLIP)
        for s,col in [('L',49),('R',76)]:
            yaw=Rotation.from_euler('y',18 if s=='L' else -18,degrees=True)
            z[:,col:col+4]=(hip.inv()*yaw).as_quat()*FLIP
            z[:,col+7:col+11]=yaw.as_quat()*FLIP
            arms.apply(z,rig,s,[event('rest',0,n)])
        support_limit(z,rig)
        return z
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s','224x384','-r','30','-i','-','-an','-vcodec','libx264','-preset',
         'veryfast','-crf','16','-threads','2','-pix_fmt','yuv420p',str(dest/'torso.mp4')]
    ren=Renderer(indoor=True)
    sheets=[]
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as video:
            for j,op in enumerate(KR+JP):
                body=BODIES[j%len(BODIES)]
                rig,_=ren.load(body)
                u=curves(op,b,.97,1 if j%2==0 else -1,1440+j)
                z=build(u,rig)
                actual=measure(rig,z)
                desc = descriptors(z,rig)
                stats[j].update(qa=inspect(z,rig),body=body,
                                descriptors=dict(zip(NAMES,desc.tolist())),
                                peak_after_ik=float(abs(actual['roll']).max()))
                theta={'forward_hinge_sweep':1.26,'bow_then_reach':1.04,'shoulder_lookback':.37,
                       'still_hip_ribbon':.18,'peek_over_shoulder':-.48}.get(op,[.1,.38,-.54,-.22,1.1,.31,3.14,-.38,1.05][j%9])
                cfg=dict(recipes[1238],aim=.89,height=.89,seed=43110+j,offset=0.,
                         distance=3.35,wear=body,theta=theta,
                         fov=41.,black=False,pants=0.,sleeve=0.,tint=16777215)
                rgb=ren.render(cfg,data=np.concatenate([z,z]))[:n]
                for frame in rgb:
                    cv2.putText(frame,op,(3,15),0,.45,(10,10,10),3,cv2.LINE_AA)
                    cv2.putText(frame,op,(3,15),0,.45,(240,246,255),1,cv2.LINE_AA)
                video.stdin.write(rgb.tobytes())
                sheets.append(np.hstack([cv2.resize(rgb[t],(108,186)) for t in (9,17,28,40,52,66,79,93,105)]))
                print(op,stats[j]['qa']['reasons'],flush=True)
            video.stdin.close()
            assert video.wait()==0
    finally:
        ren.close()
    for name,pics in [('KR',sheets[:len(KR)]),('JP',sheets[len(KR):])]:
        cv2.imwrite(str(dest/(name+'.jpg')),np.vstack(pics)[:,:,::-1])
        cv2.imwrite(str(dest/(name+'_extra.jpg')),np.vstack(pics[-4:])[:,:,::-1])
    (dest/'report.json').write_text(json.dumps(stats,indent=2,allow_nan=False))

if __name__=='__main__':
    _audit()
