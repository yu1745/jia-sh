"""CPU kinematic screen for 30 Hz Rocketbox sequences, after IK and before rendering.

This is a coarse gate for upright, stepping, and jumping phrases. It does not
simulate forces, floor work, props, or mesh collisions. All distances in metres.
"""
import numpy as np


def norm(v):
    return np.linalg.norm(v, axis=-1)


def angle(u, v):
    cosine = (u*v).sum(-1) / np.maximum(norm(u)*norm(v), 1e-10)
    return np.degrees(np.arccos(cosine.clip(-1, 1)))


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return int(np.max(edges[1::2]-edges[::2], initial=0))


def segment_distance(x, start, end):
    d = end-start
    t = ((x-start)*d).sum(-1) / np.maximum((d*d).sum(-1), 1e-10)
    return norm(x-start-d*t.clip(0, 1)[...,None])


def inspect(z, rig):
    """JSON-safe screening result. Warnings are retained, never silently rejected."""
    report = dict(ok=False, reasons=[], warnings=[])
    z = np.asarray(z)
    if z.ndim!=2 or z.shape[1]!=87 or len(z)<32 or not np.isfinite(z).all():
        report['reasons'].append('invalid_input')
        return report
    try:
        mats = rig.matrices(z).transpose(0,1,3,2)
    except ValueError:
        report['reasons'].append('invalid_transforms')
        return report
    lookup = {rig.names[j]:i for j,i in rig.joint_ids.items()}
    def point(name):
        m = mats[:,lookup[name]]
        return m[:,:3,:3] @ rig.orig[name]+m[:,:3,3]
    def pair(name):
        return np.stack([point(s+name) for s in 'LR'],1)
    def record(key, value):
        report[key] = round(float(value),5)
    def check(key, fail, warn=False):
        if fail:
            report['reasons'].append(key)
        elif warn:
            report['warnings'].append(key)

    report['frames'] = len(z)
    pelvis, chest, neck, head = map(point, ['Pelvis','Spine2','Neck','Head'])
    hip, knee, foot = map(pair, ['Thigh','Calf','Foot'])
    shoulder, elbow, hand = map(pair, ['UpperArm','Forearm','Hand'])
    rest = np.stack([rig.orig[s+'Foot'] for s in 'LR'])
    scale = np.array([.105,.105,-.105])
    targets = rest[None]+np.stack([z[:,53:56],z[:,80:83]],1)*scale
    error = norm(foot-targets).max(1)
    record('ik_error_max_m',error.max())
    record('ik_error_p95_m',np.percentile(error,95))
    check('unreachable_foot',error.max()>.17 or longest(error>.074)>=6,
          longest(error>.03)>=4)
    h = foot[:,:,1]-rest[None,:,1]
    record('min_foot_height_m',h.min())
    check('below_ground',longest(h.min(1)<-.075)>=4,h.min()<-.038)
    air = h.min(1)>.055
    report['no_support_frames'] = longest(air)
    check('unsupported',longest(air)>24,longest(air)>10)

    # Low, level feet only. Ignore brief toe pivots and swinging steps.
    plane = foot[:,:,[0,2]]
    speed = norm(np.diff(plane,axis=0))*30
    low = (h[1:]<.032)&(h[:-1]<.032)&(abs(np.diff(h,axis=0))<.007)
    slide = low & (speed>.35)
    both = slide.all(1)
    report['slide_frames'] = max(longest(slide[:,i]) for i in [0,1])
    record('ground_speed_p95_mps',np.percentile(speed[low],95) if low.any() else 0)
    check('ground_slide',longest(both)>=5 or report['slide_frames']>=14,
          report['slide_frames']>=4)

    # Approximate body centre with segment midpoints. The ankle segment is
    # enlarged by shoe support plus dynamic tolerance. Permit short
    # excursions and use a stricter threshold only for sustained static lean.
    com = (.47*(pelvis+chest)/2+.09*head+.21*(hip+knee).mean(1)/2+
           .13*(knee+foot).mean(1)/2+.10*(shoulder+elbow+hand).mean(1)/3)
    x = com[:,[0,2]]
    left, right = plane[:,0],plane[:,1]
    distance = segment_distance(x,left,right)
    for i, support in enumerate([left,right]):
        single = (h[:,1-i]>.075)&(h[:,i]<.055)
        distance[single] = norm(x-support)[single]
    speed_c = norm(np.gradient(x,axis=0))*30
    far = (distance>.285+.08*speed_c.clip(0,1.3))&~air
    record('com_support_p95_m',np.percentile(distance,95))
    report['unbalanced_frames'] = longest(far)
    check('sustained_lean',longest(far)>=15,longest((distance>.23)&~air)>=8)

    # Angle and speed outliers. Straight limbs are valid, auto-IK clamps
    # leg extension, so overreach is diagnosed from the foot residual above.
    for name,p,q,r,limit in [('knee',hip,knee,foot,166),('elbow',shoulder,elbow,hand,163)]:
        bend = angle(q-p,r-q).max(1)
        record(name+'_max_deg',bend.max())
        check(name+'_fold',longest(bend>limit)>=4,bend.max()>limit-8)
    vectors = np.stack([knee-hip,foot-knee,elbow-shoulder,hand-elbow],1)
    omega = angle(vectors[1:],vectors[:-1]).max((1,2))
    accel = norm(np.diff(np.concatenate([knee,foot,elbow,hand],1),n=2,axis=0)).max(1)
    record('joint_max_deg_frame',omega.max())
    record('joint_jump_m_frame2',accel.max())
    check('joint_snap',omega.max()>72 or accel.max()>.38,
          omega.max()>35 or accel.max()>.16)
    axis_hip = mats[:,lookup['Pelvis'],:3,0]
    axis_top = mats[:,lookup['Spine2'],:3,0]
    axes = np.stack([axis_hip,axis_top],1)
    step = angle(axes[1:],axes[:-1]).max()
    record('body_max_deg_frame',step)
    check('torso_snap',step>55,step>25)
    twist = angle(axis_hip,axis_top)
    record('torso_twist_max_deg',twist.max())
    check('torso_twist',longest(twist>120)>=3,twist.max()>90)

    # Conservative inner torso capsules. Sleeve grazes are only warnings.
    frac = np.linspace(.2,1.,5)[None,None,:,None]
    samples = np.concatenate([a[:,:,None]+(b-a)[:,:,None]*frac for a,b in
                              [(shoulder,elbow),(elbow,hand)]],2)
    radius = norm(rig.orig['LUpperArm']-rig.orig['RUpperArm'])
    gap = np.minimum(segment_distance(samples,pelvis[:,None,None],chest[:,None,None]),
                     segment_distance(samples,chest[:,None,None],neck[:,None,None]))
    near = gap.min((1,2)) / radius
    record('arm_axis_min_m',gap.min())
    report['arm_intrusion_frames'] = longest(near<.167)
    check('arm_inside_torso',report['arm_intrusion_frames']>=5,longest(near<.255)>=3)
    report['ok'] = not report['reasons']
    return report


if __name__ == '__main__':
    import sys,json
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'outputs/temporal_v5/native'))
    from rig import Rig
    directory = root/'artifacts/action_query/primitives/check'
    directory.mkdir(parents=True,exist_ok=True)
    results = {}
    for body in ['01','03','05','07','08','09','02','04']:
        rig = Rig(root/'work/rocket'/f'{body}.glb')
        def stance(n=87):
            z=np.zeros((n,87),'f')
            for k in [13,17,21,25,29,33,37,41,45,49,56,60,64,68,72,76,83]:
                z[:,k+3]=1
            z[:,11]=-.07/.105
            return z
        def rot(z,k,axis,degrees):
            z[:,k:k+4]=Rotation.from_euler(axis,np.asarray(degrees).reshape(-1,1),degrees=True).as_quat()*[-1,-1,1,1]
        cases={'short':stance(32),'long':stance(399)}
        z=stance(97);t=np.arange(len(z))
        z[:,11]-=.29*np.sin(t*np.pi/96)**2/.105
        rot(z,13,'z',18*np.cos(t*.17))
        cases['squat']=z
        z=stance(139);t=np.arange(len(z))
        for s,col in [(1,53),(-1,80)]:
            v=np.maximum(s*np.sin(t*.19),0)**2
            z[:,col+1]=.11*v/.105
            z[:,col+2]=.165*v/.105
            z[:,10]-=s*.08*v/.105
        cases['step']=z
        z=stance();v=np.sin(np.linspace(0,np.pi,14))**2
        z[10:24,11]+=.15*v/.105;z[10:24,54]=z[10:24,81]=.15*v/.105
        cases['hop']=z
        z=stance();z[:,10]=z[:,53]=z[:,80]=np.arange(len(z))*.022/.105
        cases['slide']=z
        z=stance();z[:,53]=.83/.105
        cases['unreachable']=z
        z=stance();z[:,54]=z[:,81]=.15/.105
        cases['floating']=z
        z=stance();z[:,11]=-.34/.105;z[:,10]=.50/.105
        cases['lean']=z
        z=stance();rot(z[35:36],37,'z',140)
        cases['snap']=z
        z=stance();rot(z,37,'z',-88)
        cases['pierce']=z
        z=stance();rot(z,41,'z',175)
        cases['fold']=z
        results[body]={name:inspect(z,rig) for name,z in cases.items()}
        expected={'short','long','squat','step','hop'}
        passed={k for k,r in results[body].items() if r['ok']}
        assert expected==passed,(body,passed.symmetric_difference(expected))
        print(body,len(passed),'accepted',len(cases)-len(passed),'rejected')
    (directory/'tests.json').write_text(json.dumps(results,indent=2,allow_nan=False))
