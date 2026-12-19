"""Contact-space transitions for kneeling, rocking and palm support, metres at 30 Hz."""
import numpy as np
from scipy.spatial.transform import Rotation
from primitive_hand_ik import solve as arm_ik, WRIST_HEIGHT
from primitive_stream import FLIP, WORLD

# Normalised controls at each node: rear leg, front leg, hips back, hand support, rock.
NODES = {
    'stand': (0,0,0,0,0), 'half': (1,0,0,0,0), 'kneel': (1,1,0,0,0),
    'sit': (1,1,1,0,0), 'table': (1,1,0,1,0),
    'forward': (1,1,0,1,1), 'back': (1,1,0,1,-1),
    'reach_L': (1,1,0,1,0), 'reach_R': (1,1,0,1,0),
    'open_L': (1,1,0,1,0), 'open_R': (1,1,0,1,0),
}
# The reverse of every edge is legal. No direct jump from standing to hand support.
EDGES = {('stand','half'):30, ('half','kneel'):20, ('kneel','sit'):18,
         ('kneel','table'):29, ('table','forward'):10, ('table','back'):10,
         ('back','forward'):18}
EDGES.update({('table',k):16 for k in ('reach_L','reach_R','open_L','open_R')})
PATHS = {
    'half_kneel': ['stand','half','half','stand'],
    'kneel': ['stand','half','kneel','kneel','half','stand'],
    'sit_back': ['stand','half','kneel','sit','kneel','half','stand'],
    'tabletop': ['stand','half','kneel','table','table','kneel','half','stand'],
    'rock': ['stand','half','kneel','table','back','forward','table','kneel','half','stand'],
    'floor_flow': ['stand','half','kneel','sit','kneel','table','forward','back','table','kneel','half','stand'],
    'tripod': ['stand','half','kneel','table','reach_L','table','open_R','table','kneel','half','stand'],
}

def minimum(a,b):
    if a not in NODES or b not in NODES:
        raise ValueError(f'Unknown support state {a} -> {b}')
    if a==b:return 6
    m=EDGES.get((a,b),EDGES.get((b,a)))
    if not m:raise ValueError(f'Unsupported contact transition {a} -> {b}')
    return m

def itinerary(path,n,rng):
    if not path or path[0]!='stand' or path[-1]!='stand' or len(path)<3:
        raise ValueError('Enter and leave a phrase standing')
    lengths=np.array([minimum(a,b) for a,b in zip(path,path[1:])])
    extra=n-1-int(lengths.sum())
    if extra<0:raise ValueError(f'Need {n-extra} frames to perform {path}')
    weights=np.sqrt(lengths)*rng.uniform(.52,1.48,len(lengths))
    lengths+=rng.multinomial(extra,weights/weights.sum())
    return [[int(t),key] for t,key in zip(np.r_[0,np.cumsum(lengths)],path)]

def smooth(x):
    t=np.clip(x,0.,1.)
    return t**3*(10+t*(-15+6*t))

def curves(knots,n):
    if knots[0]!=[0,'stand'] or knots[-1]!=[n-1,'stand']:
        raise ValueError('A floor phrase must begin and end in the common standing stance')
    ctrl=np.zeros((n,5))
    for (p,a),(q,b) in zip(knots,knots[1:]):
        if q-p<minimum(a,b):raise ValueError('Support transition too short')
        t=smooth(np.linspace(0,1,q-p+1))[:,None]
        ctrl[p:q+1]=(1-t)*NODES[a]+t*NODES[b]
    return ctrl.T

def release(knots,n,side):
    """Release one hand only while the opposite palm and both knees stay planted."""
    out=np.zeros((n,2))
    for (p,a),(q,b) in zip(knots,knots[1:]):
        t=smooth(np.linspace(0,1,q-p+1))
        for i,k in enumerate(('reach_'+side,'open_'+side)):
            out[p:q+1,i]=(1-t)*(a==k)+t*(b==k)
    return out.T

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)

def roll_curve(phrase,n):
    p=phrase.get('roll')
    if p is None:return np.zeros(n)
    if not 0<=p['degrees']<=10 or not 1<=p['cycles']<=max(2,n//32):
        raise ValueError('Unsafe roll curve')
    return p['degrees']*np.sin(np.linspace(0,p['cycles']*2*np.pi,n)+p['phase'])

def solve(z,rig,phrase,cal):
    n=len(z)
    a,b,s,h,rock=curves(phrase['knots'],n)
    f=phrase['strength']
    d=phrase['direction']
    o=rig.orig
    ky=cal['knee']
    kz=-phrase['stride']
    kx=phrase['width']
    # Shift towards the grounded foot first, then transfer onto the planted knee.
    root=np.zeros((n,3))
    root[:,0]=d*(-.094*np.sin(np.pi*a)+.074*np.sin(np.pi*b))
    root[:,2]=kz*(.82*a*a+.18*b)-(.125+.086*f)*s+(.018*h+.048*f*rock)
    # During double-knee support, both femurs must retain their length.
    # Solve for roll from a small lateral shift. The hip midpoint's offset
    # from the knee midpoint must be orthogonal to the half-width difference.
    signal=roll_curve(phrase,n)
    x=.006*signal*b*(1-h)
    root[:,0]+=x
    radius=np.linalg.norm(o['LThigh']-o['LCalf'])
    hip_width=(o['LThigh'][0]-o['RThigh'][0])*.5
    roll=np.zeros(n)
    for _ in range(3):
        dx=kx-hip_width*np.cos(roll)
        height=np.sqrt(np.maximum(.001,radius**2-dx**2-(hip_width*np.sin(roll))**2
                                  -x**2-(root[:,2]-kz)**2))
        roll=np.arcsin(np.clip(x*dx/(hip_width*height),-.2,.2))
    angle=np.rad2deg(roll)+signal*a*(1-b)
    hiprot=Rotation.from_euler('ZX',np.c_[angle,7*a+14*s+94*h],degrees=True)
    z[:,13:17]=hiprot.as_quat()*FLIP
    phase=np.linspace(0,phrase['cycles']*np.pi*2,n)
    free=a*(1-h)*(1-.75*s)
    yaw=d*15*f*free*np.sin(phase)
    tilt=7*f*free*np.sin(phase+.4)
    chest=10*a+19*s+(cal['table_pitch']-10)*h+15*np.sin(np.pi*a)
    z[:,17:21]=Rotation.from_euler('YXZ',np.c_[yaw,chest,tilt],degrees=True).as_quat()*FLIP
    z[:,25:29]=Rotation.from_euler('x',(-5*a-11*s-31*h)[:,None],degrees=True).as_quat()*FLIP
    contacts={'air':np.zeros(n,bool)}
    legs=[]
    for side,sign,k in [('L',1,33),('R',-1,60)]:
        # Plant the rear toe before the knee arrives, both on descent and ascent.
        u=smooth(a/.85) if sign==d else b
        foot=o[side+'Foot']
        l=np.linalg.norm(o[side+'Thigh']-o[side+'Calf'])
        m=np.linalg.norm(foot-o[side+'Calf'])
        hip=o['Pelvis']+hiprot.apply(o[side+'Thigh']-o['Pelvis'])
        knee=np.array([sign*kx,ky,kz])
        flat=foot+[sign*.042,cal['sole'],0.]
        fy=cal['toe']
        tucked=np.array([sign*kx,fy,kz-np.sqrt(m*m-(fy-ky)**2)])
        ankle=flat+(tucked-flat)*u[:,None]
        ankle[:,1]+=.082*np.sin(np.pi*u)
        z[:,k+20:k+23]=(ankle-foot)/WORLD
        rot=Rotation.from_euler('YX',np.c_[sign*12*(1-u),66*u],degrees=True)
        z[:,k+23:k+27]=rot.as_quat()*FLIP
        contacts[side+'Foot']=np.where(((u==0)|(u==1))[:,None],ankle,np.nan)
        planted=(a==1) if sign==d else (b==1)
        contacts[side+'Calf']=np.where(planted[:,None],knee,np.nan)
        legs.append((k,u,hip,knee,ankle,rot))
        if sign==d:
            # Closed-chain support. Choose hip height to preserve femur length.
            horiz=(root+hip-knee)[:,[0,2]]
            y=ky+np.sqrt(np.maximum(0,l*l-(horiz**2).sum(1)))-hip[:,1]
            root[:,1]=(cal['stance']+cal['sole'])*(1-a)+y*a
    z[:,10:13]=root/WORLD
    for k,u,hip,knee,ankle,rot in legs:
        p=hip+root
        axis=unit(np.cross(knee-p,ankle-p))
        ref=rot.as_matrix()[:,:,0]
        w=smooth((u-.35)/.60)[:,None]
        normal=unit((1-w)*ref+w*axis)
        delta=Rotation.from_quat(np.c_[np.cross([1.,0.,0.],normal),1+normal[:,0]])
        z[:,k+16:k+20]=(hiprot.inv()*delta).as_quat()*FLIP
    if np.any(h):
        for side,sign in [('L',1),('R',-1)]:
            forward,lateral=release(phrase['knots'],n,side)
            released=forward+lateral
            wrist=np.tile([sign*phrase['palms'],WRIST_HEIGHT,kz+.488],(n,1))
            # Reach before taking weight. Lift the wrist on approach/release.
            wrist[:,1]+=.21*(1-h)
            wrist[:,0]+=sign*(.063*forward+(.26+.095*f)*lateral)
            wrist[:,2]+=(.287+.082*f)*forward
            wrist[:,1]+=(.206+.068*f)*released+.029*np.sin(np.pi*released)
            arm_ik(z,rig,side,wrist,smooth(h*1.65))
            contacts[side+'Hand']=np.where(((h==1)&(released==0))[:,None],wrist,np.nan)
    return contacts
