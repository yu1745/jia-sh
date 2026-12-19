"""Evaluate prescribed and actual support on 30 Hz Rocketbox poses (XYZ metres).

inspect(z, rig, contacts) takes n x 87 frames and a dictionary. The LFoot,
RFoot, LCalf, RCalf, LHand, RHand arrays are n x 3 world positions of the
bones' origins. All-NaN rows or absent arrays indicate no contact. Boolean
air[n] marks free flight. Ankle goals may rise onto toes. Reports are JSON-safe.
"""
from itertools import combinations
import numpy as np

JOINTS = ('LFoot', 'RFoot', 'LCalf', 'RCalf', 'LHand', 'RHand')
FPS = 30.0
G = 9.81


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _events(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int))).reshape(-1, 2)


def _run(mask):
    spans = _events(mask)
    return int(np.max(spans[:, 1] - spans[:, 0], initial=0))


def _max(x):
    return round(float(np.max(x, initial=0)), 6)


def _p95(x):
    return round(float(np.percentile(x, 95)), 6) if x.size else 0.


def _points(z, rig):
    mats = rig.matrices(z).transpose(0, 1, 3, 2)
    ids = {rig.names[j]: k for j, k in rig.joint_ids.items()}
    keys = JOINTS + ('Pelvis', 'Spine2', 'Neck', 'Head', 'LThigh', 'RThigh',
                     'LUpperArm', 'RUpperArm', 'LForearm', 'RForearm')
    points = {}
    for key in keys:
        m = mats[:, ids[key]]
        points[key] = m[:, :3, :3] @ rig.orig[key] + m[:, :3, 3]
    axes = mats[:, [ids[k] for k in ('Pelvis', 'Spine2', 'Head')], :3, :3]
    return points, axes


def _support_gap(center, points, active):
    """Distance to the convex hull of active projected joints, including 1/2-point cases."""
    delta = points-center[:, None]
    gap = np.where(active, _norm(delta), np.inf).min(1)
    for i, j in combinations(range(len(JOINTS)), 2):
        a = delta[:, i]
        u = delta[:, j]-a
        t = np.clip(-(a*u).sum(1)/np.maximum((u*u).sum(1), 1e-12), 0, 1)
        gap = np.minimum(gap, np.where(active[:, i] & active[:, j],
                                       _norm(a+t[:, None]*u), np.inf))
    # For exterior points all vertices fit in an open semicircle about the point.
    angles = np.arctan2(delta[:, :, 1], delta[:, :, 0])
    angles = np.sort(np.where(active, angles, np.inf), axis=1)
    count = active.sum(1)
    last = angles[np.arange(len(count)), np.maximum(0, count-1)]
    first = np.where(count > 0, angles[:, 0], 0.)
    gaps = np.diff(np.where(np.isfinite(angles), angles, first[:, None]), axis=1)
    inside = (count >= 3) & (gaps.max(1) <= np.pi) & (first+2*np.pi-last <= np.pi)
    return np.where(inside | (count == 0), 0., gap)


def _flight(com, air, clearance, check):
    events = []
    for lo, hi in _events(air):
        span = int(hi-lo)
        block = com[lo:hi]
        row = dict(first=int(lo), frames=span, clearance_max_m=_max(clearance[lo:hi]))
        events.append(row)
        check('air_too_long', span > 33, span > 24)
        check('no_liftoff', span >= 7 and row['clearance_max_m'] < .007,
              span < 4)
        if span < 5:
            continue
        t = (np.arange(span)-(span-1)/2)/FPS
        coeff = np.polyfit(t, block, 2)
        g_fit = -2.*coeff[0, 1]
        # Fit initial position and velocity only, under known gravity.
        degrav = block.copy()
        degrav[:, 1] += G*t*t/2.
        projection = np.column_stack((t, np.ones_like(t))) @ np.polyfit(t, degrav, 1)
        residual = _norm(degrav-projection)
        row.update(gravity_mps2=round(float(g_fit), 5), residual_max_m=_max(residual),
                   residual_rms_m=round(float(np.sqrt(np.mean(residual**2))), 6))
        # Tolerate small errors in segment mass and clip-edge events.
        check('nonballistic', (span >= 9 and not 2.5 < g_fit < 18.5)
              or (span >= 5 and np.ptp(block[:, 1]) < .003)
              or residual.max() > .105 or np.mean(residual**2) > .05**2,
              abs(g_fit-G) > 3.8 or residual.max() > .05)
        if lo > 0 and hi < len(com) and span >= 9:
            rise = block[:, 1].max()-max(block[0, 1], block[-1, 1])
            row['rise_m'] = round(float(rise), 6)
            check('missing_apex', span >= 12 and rise < .005, rise < .015)
    return events


def center(points):
    """Approximate center of mass from segment midpoints."""
    pelvis, chest, head = [points[k] for k in ('Pelvis', 'Spine2', 'Head')]
    def pair(k):return (points['L'+k]+points['R'+k])*.5
    return (.47*(pelvis+chest)/2+.09*head+.21*(pair('Thigh')+pair('Calf'))/2+
            .13*(pair('Calf')+pair('Foot'))/2+.10*(pair('UpperArm')+pair('Forearm')+pair('Hand'))/3)

def inspect(z, rig, contacts):
    """Check post-IK geometry without changing the controls or the support schedule."""
    result = dict(ok=False, reasons=[], warnings=[])
    def check(code, reject, warn=False):
        if reject and code not in result['reasons']:
            result['reasons'].append(code)
        if warn and not reject and code not in result['warnings']:
            result['warnings'].append(code)
    try:
        z = np.asarray(z, dtype=float)
        if z.ndim != 2 or z.shape[1] != 87 or len(z) < 90 or not np.isfinite(z).all():
            raise ValueError
        n = len(z)
        missing = np.full((n, 3), np.nan)
        targets = np.stack([np.asarray(contacts.get(k, missing), float) for k in JOINTS], 1)
        air = np.asarray(contacts['air'])
        if targets.shape != (n, 6, 3) or air.shape != (n,) or air.dtype.kind != 'b':
            raise ValueError
        active = np.isfinite(targets).all(2)
        if not (active | np.isnan(targets).all(2)).all():
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError):
        result['reasons'].append('invalid_input')
        return result
    try:
        points, axes = _points(z, rig)
    except (ValueError, FloatingPointError):
        result['reasons'].append('invalid_transforms')
        return result
    actual = np.stack([points[k] for k in JOINTS], 1)
    supported = active.any(1)
    undeclared = ~air & ~supported
    result.update(frames=n, air_frames=int(air.sum()), unassigned_frames=int(undeclared.sum()))
    check('undeclared_air', undeclared.any())
    check('air_with_support', (air & supported).any())
    # Absolute ankle heights are calibrated per avatar. High heels and toe
    # pivots can raise the ankle, even while the forefoot remains planted.
    rest = [rig.orig[k][1] for k in JOINTS[:2]]
    ground = np.array([*rest, .06, .06, .04, .04])
    ceiling = ground + [.145, .145, .078, .078, .072, .072]
    h = actual[:, :, 1]
    result['joint_min_height_m'] = round(float(h.min()), 6)
    check('floor_penetration', h.min() < -.065 or _run(h.min(1)<-.023) >= 4, h.min()<-.01)
    elevated = np.where(active, h-ceiling, np.inf).min(1)
    check('floating_support', _run(supported & (elevated > 0)) >= 3,
          np.any(supported & (elevated > 0)))
    # Target residual and drift are different; a moving target may have zero residual.
    gaps = _norm(actual-targets)
    result['ik_error_max_m'] = _max(gaps[active])
    result['ik_error_p95_m'] = _p95(gaps[active])
    result['contacts'] = {}
    for i, key in enumerate(JOINTS):
        mask = active[:, i]
        error = gaps[:, i]
        plane = actual[:, i, [0, 2]]
        transitions = mask[:-1] & mask[1:]
        speed = _norm(np.diff(plane, axis=0))*FPS
        drift = max((_max(_norm(plane[a:b]-plane[a])) for a, b in _events(mask)), default=0.)
        slide = _run(transitions & (speed > .37))
        result['contacts'][key] = dict(frames=int(mask.sum()), error_max_m=_max(error[mask]),
                                      drift_m=drift, slide_frames=slide,
                                      speed_p95_mps=_p95(speed[transitions]))
        check('contact_ik', np.any(mask & (error>.145)) or _run(mask & (error>.077)) >= 4,
              np.any(mask & (error>.035)))
        check('contact_height', _run(mask & (h[:, i] > ceiling[i]+.024)) >= 5,
              np.any(mask & (h[:, i] > ceiling[i])))
        check('contact_slide', drift > .17 or slide >= 7, drift > .064 or slide >= 3)

    pelvis, chest, head = [points[k] for k in ('Pelvis', 'Spine2', 'Head')]
    def pair(k):
        return np.stack([points[s+k] for s in 'LR'], 1)
    hip, knee, foot = map(pair, ['Thigh', 'Calf', 'Foot'])
    shoulder, elbow, hand = map(pair, ['UpperArm', 'Forearm', 'Hand'])
    com = center(points)
    x = com[:, [0, 2]]
    distance = _support_gap(x, actual[:, :, [0, 2]], active)
    result['com_support_p95_m'] = _p95(distance[supported])
    result['com_support_max_m'] = _max(distance[supported])
    speed = _norm(np.gradient(x, axis=0))*FPS
    far = distance > .28 + .09*speed.clip(0, 1.5)
    result['unbalanced_frames'] = _run(far)
    check('sustained_lean', _run(far) >= 14 or _run(distance>.51) >= 6,
          _run(distance>.21) >= 8)
    vectors = np.stack([knee-hip, foot-knee, elbow-shoulder, hand-elbow], 1)
    vectors = vectors/np.maximum(_norm(vectors)[..., None], 1e-9)
    for label,idx,limit in [('knee',0,166),('elbow',2,163)]:
        angle = np.degrees(np.arccos((vectors[:,idx]*vectors[:,idx+1]).sum(-1).clip(-1,1))).max(1)
        result[label+'_max_deg'] = _max(angle)
        check(label+'_fold',_run(angle>limit)>=4,angle.max()>limit-8)
    # Check an inner torso capsule. This deliberately allows light sleeve contact.
    frac = np.linspace(.2,1.,5)[None,None,:,None]
    samples = np.concatenate([a[:,:,None]+(b-a)[:,:,None]*frac for a,b in
                              [(shoulder,elbow),(elbow,hand)]],2)
    def capsule(a,b):
        u=(b-a)[:,None,None]
        v=samples-a[:,None,None]
        f=(u*v).sum(-1)/np.maximum((u*u).sum(-1),1e-10)
        return _norm(v-u*f.clip(0,1)[...,None]).min((1,2))
    radius=_norm(rig.orig['LUpperArm']-rig.orig['RUpperArm'])
    near=np.minimum(capsule(pelvis,chest),capsule(chest,points['Neck']))/radius
    result['arm_intrusion_frames']=_run(near<.167)
    check('arm_inside_torso',_run(near<.167)>=5,_run(near<.255)>=3)
    thigh_gap=np.minimum(*[capsule(hip[:,i],knee[:,i]) for i in range(2)])
    result['arm_thigh_min_m']=round(float(thigh_gap.min()),6)
    check('arm_inside_thigh',_run(thigh_gap<.056)>=3,_run(thigh_gap<.077)>=4)
    cosine = (vectors[:-1]*vectors[1:]).sum(-1)
    step = np.degrees(np.arccos(cosine.clip(-1, 1))).max()
    turn = np.degrees(np.arccos((((axes[1:]*axes[:-1]).sum((-1,-2))-1)/2).clip(-1, 1))).max()
    accel = _norm(np.diff(np.concatenate([actual, elbow, shoulder], 1), n=2, axis=0)).max()
    result.update(joint_max_deg_frame=_max(step), torso_max_deg_frame=_max(turn),
                  joint_jump_m_frame2=_max(accel))
    check('joint_snap', step > 73 or turn > 58 or accel > .38,
          step > 36 or turn > 30 or accel > .16)
    result['flights'] = _flight(com, air, (h-ground).min(1), check)
    result['warnings'] = [k for k in result['warnings'] if k not in result['reasons']]
    result['ok'] = not result['reasons']
    return result


if __name__ == '__main__':
    import sys,json
    from pathlib import Path
    from scipy.spatial.transform import Rotation
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'outputs/temporal_v5/native'))
    from rig import Rig, align
    out = root/'artifacts/action_query/primitives_v2/contacts'
    out.mkdir(parents=True,exist_ok=True)
    results = {}
    scale = np.array([.105,.105,-.105])
    flip = np.array([-1,-1,1,1])
    rng = np.random.default_rng(445)
    for body in ['01','03','05','07','08','09','02','04']:
        rig = Rig(root/'work/rocket'/f'{body}.glb')
        # Mirror the torso/leg/width scaling used during generation.
        leg, upper, width = rng.uniform([.91,.94,.9],[1.09,1.06,1.1])
        center_y = rig.orig['Pelvis'][1]
        for k, v in rig.orig.items():
            sy = leg if v[1] < center_y-.001 else upper
            rig.orig[k] = v*[width,sy,1]+np.array([0,(leg-sy)*center_y,0])
        rig.tree = [(j,p,k,rig.orig[k]) for j,p,k,_ in rig.tree]
        def stand(n=128):
            z=np.zeros((n,87),'f')
            for k in [13,17,21,25,29,33,37,41,45,49,56,60,64,68,72,76,83]:
                z[:,k+3]=1
            z[:,11]=-.07/.105
            return z
        def contacts(z, keys=JOINTS[:2]):
            pos,_ = _points(z,rig)
            return {k:pos[k].copy() if k in keys else np.full((len(z),3),np.nan)
                    for k in JOINTS} | {'air':np.zeros(len(z),bool)}
        def floor(hands):
            z=stand()
            l=rig.orig
            length=_norm(l['LThigh']-l['LCalf'])
            z[:,11]=(.06+length-l['LThigh'][1])/.105
            for side, col in [('L',53),('R',80)]:
                shin=_norm(l[side+'Calf']-l[side+'Foot'])
                ankle = l[side+'Thigh'].copy()
                ankle[1]=.098
                ankle[2]-=np.sqrt(shin*shin-(ankle[1]-.06)**2)
                z[:,col:col+3]=(ankle-l[side+'Foot'])/scale
            if hands:
                base=Rotation.from_euler('x',88,degrees=True)
                z[:,13:17]=base.as_quat()*flip
                z[:,49:53]=z[:,76:80]=base.inv().as_quat()*flip
                trunk=Rotation.from_euler('x',122,degrees=True)
                z[:,17:21]=trunk.as_quat()*flip
                pos,_ = _points(z,rig)
                for side, channel, sign in [('L',37,1),('R',64,-1)]:
                    a,b,c = [l[side+k] for k in ('UpperArm','Forearm','Hand')]
                    length = _norm(a-b)+_norm(b-c)
                    down = (pos[side+'UpperArm'][0,1]-.04)/length
                    assert 0<down<1
                    motion = align(np.array([[sign*.814,-.581,0]]),
                                   np.array([[0,-down,np.sqrt(1-down**2)]]))[0]
                    z[:,channel:channel+4]=(trunk.inv()*Rotation.from_matrix(motion)).as_quat()*flip
            return z
        def launch(frames=16):
            z=stand()
            c=contacts(z)
            span=slice(22,22+frames)
            c['air'][span]=True
            for key in JOINTS:
                c[key][span]=np.nan
            t=np.arange(1,frames+1)/FPS
            z[span,11]+=G*t*((frames+1)/FPS-t)/2/.105
            z[span,54]=z[span,81]=z[span,11]+.07/.105
            return z,c
        r = results[body] = {}
        def test(name,z,c=None):
            r[name] = inspect(z, rig, contacts(z) if c is None else c)
        test('standing',stand(90))
        z=floor(False)
        test('kneeling',z,contacts(z,JOINTS[2:4]))
        z=floor(True)
        test('all_fours',z,contacts(z,JOINTS[2:]))
        z=stand(301)
        z[:,54]=.078/.105
        test('heel_lift',z)
        test('jump',*launch())
        z=stand()
        c=contacts(z)
        c['LFoot'][:,0]+=.16
        test('off_target',z,c)
        z=stand()
        z[:,10]=z[:,53]=z[:,80]=np.arange(len(z))*.022/.105
        test('sliding',z)
        z=stand()
        z[:,11]=-.34/.105
        z[:,10]=.52/.105
        test('unstable',z)
        z=stand()
        z[46,37:41]=Rotation.from_euler('z',145,degrees=True).as_quat()*flip
        test('snap',z)
        z,c=launch()
        c['air'][:]=False
        test('missing_air',z,c)
        z=stand()
        c=contacts(z)
        c['air'][51:66]=True
        test('conflict',z,c)
        z,c=launch()
        z[22:38,11]=.10/.105
        z[22:38,54]=z[22:38,81]=.17/.105
        test('hover',z,c)
        z=stand()
        z[:,54]=z[:,81]=.25/.105
        test('fake_foot_support',z)
        z=stand()
        test('fake_hand_support',z,contacts(z,JOINTS[4:]))
        c=contacts(z)
        c['LFoot'][42,0]=np.nan
        test('broken_contact',z,c)
        valid = {'standing','kneeling','all_fours','heel_lift','jump'}
        passed = {k for k,v in r.items() if v['ok']}
        assert passed == valid, (body,passed.symmetric_difference(valid))
        import primitive_jump as jump
        for op in jump.OPS:
            for idx,strength in enumerate([.35,.67,1.]):
                z=stand([90,181,300][idx])
                air=jump.apply(z,rig,op,strength,1 if idx%2 else -1,316+idx)
                c={'air':air}
                for k,col in zip(JOINTS[:2],[53,80]):
                    c[k]=rig.orig[k]+z[:,col:col+3]*scale
                    c[k][air]=np.nan
                test(op+str(idx),z,c)
        bad={k:v['reasons'] for k,v in list(r.items())[15:] if not v['ok']}
        print(body,'5 controls passed, 10 controls rejected, jump failures',bad)
    (out/'tests.json').write_text(json.dumps(results,indent=2,allow_nan=False))
