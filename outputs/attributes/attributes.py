"""Motion attributes from anatomical landmarks. No camera translation or joint coordinates in the output."""
import numpy as np

# Canonical frame, +X towards the dancer's anatomical left when facing us,
# +Y up, +Z towards the observer. Each consecutive pair is left, right.
LANDMARKS = [side + '_' + joint for joint in
             ('shoulder','elbow','wrist','hip','knee','ankle') for side in ('left','right')]
SMPL22 = [16,17,18,19,20,21,1,2,4,5,7,8]


def length(x):
    return np.linalg.norm(x, axis=-1)


def dot(a,b):
    return (a*b).sum(-1)


def unit(x, eps=1e-7):
    n = length(x)[...,None]
    return x / np.where(n > eps, n, np.nan)


def horizontal(x):
    u = unit(x).copy()
    u[:,1] = 0
    # Near-vertical left-right axes do not determine yaw reliably.
    return unit(u, .10)


def forward(left):
    return np.cross(left, [0.,1.,0.])


def angle(u,v):
    a,b = unit(u),unit(v)
    return np.arctan2(length(np.cross(a,b)), dot(a,b))


def extract(joints, fps, *, waist=None, head=None, frame=None):
    """One sequence in LANDMARKS order. Optional relative rotations use Ry Rx Rz.
    Unobserved coordinates/rotations should be NaN. No interpolation across gaps.
    """
    j = np.asarray(joints, dtype=np.float64)
    if j.ndim != 3 or j.shape[1:] != (12,3) or not len(j):
        raise ValueError('Expected nonempty [time,12,3] canonical landmarks')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid fps')
    n = len(j)
    frame = np.arange(n) if frame is None else np.asarray(frame)
    if frame.shape != (n,) or not np.issubdtype(frame.dtype,np.integer) or (np.diff(frame)<=0).any():
        raise ValueError('Expected increasing integer source frame IDs')
    data, groups, units = {}, [], []
    def add(group, key, values, units_name='ratio'):
        data[key] = values
        groups.append(group)
        units.append(units_name)

    shoulder = j[:,0] - j[:,1]
    hip = j[:,6] - j[:,7]
    spine = unit(j[:,:2].mean(1) - j[:,6:8].mean(1))
    sh, pel = horizontal(shoulder), horizontal(hip)
    def inclination(x):
        return np.arcsin(np.clip(x,-1,1))
    add('trunk','bend',inclination(dot(spine,forward(pel))),'rad')
    add('trunk','lean_left',inclination(dot(spine,pel)),'rad')
    add('trunk','upright',spine[:,1])
    add('trunk','shoulder_tilt',inclination(unit(shoulder)[:,1]),'rad')
    add('trunk','hip_tilt',inclination(unit(hip)[:,1]),'rad')
    add('trunk','twist_sin',dot(sh,-forward(pel)))
    add('trunk','twist_cos',dot(sh,pel))

    # Optional joint rotations stay separate from the transferable geometry.
    # Pitch is bounded. Roll and yaw are circular and undefined at gimbal lock.
    for prefix,matrix in [('waist',waist),('head',head)]:
        r = np.full((n,3,3),np.nan) if matrix is None else np.asarray(matrix)
        if r.shape != (n,3,3):
            raise ValueError('Expected [time,3,3] for '+prefix)
        add('relative',prefix+'_pitch',inclination(-r[:,1,2]),'rad')
        for axis,x,y in [('yaw',r[:,0,2],r[:,2,2]),('roll',r[:,1,0],r[:,1,1])]:
            norm = np.hypot(x,y)
            norm = np.where(norm>.05,norm,np.nan)
            add('relative',prefix+'_'+axis+'_sin',x/norm)
            add('relative',prefix+'_'+axis+'_cos',y/norm)

    # Local direction cosines deliberately discard segment length.
    for part,i,base in [('arm',0,sh),('leg',6,pel)]:
        for side,offset in [('left',0),('right',1)]:
            k = i+offset
            g = side+'_'+part
            a,b = j[:,k+2]-j[:,k], j[:,k+4]-j[:,k+2]
            for label,v in [('upper',unit(a)),('lower',unit(b))]:
                add(g,g+'_'+label+'_up',v[:,1])
                add(g,g+'_'+label+'_out',dot(v,base)*(1-2*offset))
                add(g,g+'_'+label+'_forward',dot(v,forward(base)))
            add(g,side+('_elbow' if i==0 else '_knee'),angle(a,b),'rad')
            add(g,g+'_reach',length(unit(a)+unit(b))*.5)

    for name,i in [('arm',0),('leg',6)]:
        a,b = j[:,i+2]-j[:,i], j[:,i+3]-j[:,i+1]
        add('whole',name+'_spread',angle(a,b),'rad')
        add('whole',name+'_end_spread',angle(j[:,i+4]-j[:,i],j[:,i+5]-j[:,i+1]),'rad')
    # Both knees must flex for this attribute. A single high knee does not imply a squat.
    add('whole','both_knees',np.minimum(data['left_knee'],data['right_knee']),'rad')
    add('whole','arm_asymmetry',data['left_arm_upper_up']-data['right_arm_upper_up'])
    for key,u in [('hip',pel),('shoulder',sh)]:
        add('view',key+'_heading_sin',-u[:,2])
        add('view',key+'_heading_cos',u[:,0])

    state = np.column_stack(list(data.values())).astype(np.float32)
    valid = np.isfinite(state)
    state[~valid] = 0
    speed = np.zeros_like(state)
    speed_valid = np.zeros_like(valid)
    # Backward difference in physical seconds, including derivatives of sin/cos.
    speed_valid[1:] = valid[:-1] & valid[1:] & (np.diff(frame)==1)[:,None]
    speed[1:] = np.diff(state,axis=0)*fps
    speed[~speed_valid] = 0
    return dict(state=state, speed=speed, valid=valid, speed_valid=speed_valid,
                frame=frame, fps=np.float64(fps), names=np.array(list(data)),
                groups=np.array(groups), units=np.array(units), version=np.array('v1'))
