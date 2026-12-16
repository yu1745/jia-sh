"""V4 motion scores. Keep V3 available verbatim for comparison."""
from pathlib import Path
import numpy as np,sys,copy
from scipy.ndimage import gaussian_filter1d,maximum_filter1d,minimum_filter1d
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'semantic_v3'))
import scorer as prior
from scorer import names,limits,mix,K,old,s,ramp,dot,norm
cfg=copy.deepcopy(prior.cfg)
cfg.update(version=4,isolation=dict(heading_sigma_s=.052,neutral_sigma_s=.45,span_radius_s=7/30,
    span_floor_deg=3,span_full_deg=10,full_scale_deg=36))
cfg['rules']['hip_twist']['label']='骨盆局部转动'
cfg['rules']['chest_twist']['label']='胸部局部转动（肩线代理）'

def isolation(j,fps):
    """Split common signed travel BEFORE measuring local angular excursions.
    Positive is toward anatomical left in the frontal neutral stance. No angle
    difference is split between body parts, and stationary offsets have no drive.
    """
    p=cfg['isolation']
    def avg(x,t):return gaussian_filter1d(x,t*fps,axis=0,mode='nearest')
    def axis(k):
        line=j[:,k]-j[:,k+1]
        confidence=np.hypot(line[:,0],line[:,2])/np.maximum(norm(line),1e-6)
        return avg(np.degrees(s.heading(line)),p['heading_sigma_s']),confidence
    hip,hq=axis(11)
    chest,cq=axis(5)
    dh,dc=np.diff(hip),np.diff(chest)
    # Co-rotation is the signed common part. If both turn together the weaker
    # increment has no local component. Opposing increments are kept intact.
    shared=np.where(dh*dc>0,np.sign(dh)*np.minimum(abs(dh),abs(dc)),0.)
    common=np.r_[0.,np.cumsum(shared)]
    def local(angle,quality):
        residual=angle-common
        excursion=residual-avg(residual,p['neutral_sigma_s'])
        size=2*max(1,round(fps*p['span_radius_s']))+1
        span=maximum_filter1d(angle,size,mode='nearest')-minimum_filter1d(angle,size,mode='nearest')
        moving=ramp(span,p['span_floor_deg'],p['span_full_deg'])
        reliable=ramp(quality,.30,.68)
        # Requiring local excursion as well prevents static offsets and strong
        # whole-body spins from being attributed to an isolated body segment.
        lim=p['full_scale_deg']
        return np.clip(excursion,-lim,lim)*moving*reliable
    return local(hip,hq),local(chest,cq),common

def score(j,fps=30,theta=0.,visible=None):
    def avg(x,t):return gaussian_filter1d(x,t*fps,axis=0,mode='nearest')
    def shift(x,t):return x[np.clip(np.arange(len(x))+round(t*fps),0,len(x)-1)]
    def diff(x,t):return shift(x,t)-shift(x,-t)
    def sign(x,a,b):return np.sign(x)*ramp(abs(x),a,b)
    def peak(x,t):return maximum_filter1d(x,2*round(t*fps)+1,axis=0,mode='nearest')
    def band(x,t=.44):return x-avg(x,t)
    def circle(x,y):
        # Signed swept area, requiring motion on both axes over the same interval.
        a,b=band(x,.42),band(y,.42)
        da,db=diff(a,.09),diff(b,.09)
        flow=avg(a*db-b*da,.16)
        balanced=np.sqrt(avg(a*a,.2)*avg(b*b,.2))
        return sign(flow,.00075,.004)*ramp(balanced,.00045,.0023)
    v,h,cue=s.detect(j,cfg,fps)
    full=np.asarray(j,float)
    j=avg(full,.035)
    sh,el,wr,hip,kn,ft=[j[:,i:i+2] for i in range(5,17,2)]
    a,b,p=sh.mean(1),hip.mean(1),ft.mean(1)
    leg=np.median(norm(kn-hip)+norm(ft-kn))
    if visible is None:
        pelvis,chest,common=isolation(j,fps)
    else:
        # Restrict evidence for local twists to the frames seen by the student.
        lo,hi,step=visible.indices(len(j))
        assert step==1 and hi>lo
        parts=isolation(avg(full[lo:hi],.035),fps)
        pelvis,chest,common=[np.pad(a,(lo,len(j)-hi),mode='edge') for a in parts]
    # Heading already includes pelvis rotation. Subtract the same smoothed
    # contribution that the fixed decoder adds, even for large excursions.
    base=h-avg(pelvis,cfg['smoothing_s'])
    yaw=np.radians(base)
    left=np.stack([np.cos(yaw),yaw*0,-np.sin(yaw)],1)
    front=np.stack([np.sin(yaw),yaw*0,np.cos(yaw)],1)
    v['hip_twist']=np.clip(pelvis/cfg['isolation']['full_scale_deg'],-1,1)
    v['chest_twist']=np.clip(chest/cfg['isolation']['full_scale_deg'],-1,1)
    v['turn']=sign(diff(common,.28),20,105)
    def direction(x,axis):return dot(x,axis)/leg
    # Estimate common travel from foot midpoint, then separate torso and pelvis.
    hx,hz=[direction(b-p,k) for k in (left,front)]
    cx,cz=[direction(a-p,k) for k in (left,front)]
    support=.40+.60*cue['support']
    for key,u,w in [('hip_side',hx,cx),('hip_front',hz,cz)]:
        motion=band(u)
        share=.46+.54*ramp(abs(motion)-abs(band(w)),-.04,.04)
        v[key]=sign(motion,.014,.112)*share*support
    v['hip_circle']=circle(hx,hz)*support
    v['hip_hit']=sign(band(hx,.095),.012,.055)*support
    v['hip_hike']=sign((hip[:,0,1]-hip[:,1,1])/norm(hip[:,0]-hip[:,1]).clip(.001),.04,.29)
    v['chest_circle']=circle(cx-hx,cz-hz)
    v['body_wave']=circle(band(cz),band(hz))
    v['shoulder_tilt']=sign((sh[:,0,1]-sh[:,1,1])/norm(sh[:,0]-sh[:,1]).clip(.001),.06,.38)
    # Slow state, directed transition and bidirectional knee pulses are distinct.
    level=v.pop('squat')
    v.pop('twist')
    v['level']=avg(level,.13)
    height=(b[:,1]-ft[:,:,1].min(1))/leg
    flex=cue['knee']
    trend=diff(avg(level,.17),.20)
    v['drop']=ramp(trend,.075,.53)
    v['rise']=ramp(-trend,.075,.53)
    rate=diff(height,.085)
    # Two opposite excursions in the neighbourhood reject a single descent.
    repeated=ramp(np.minimum(peak(rate,.38),peak(-rate,.38)),.012,.062)
    v['bounce']=sign(band(height,.17),.005,.046)*repeated*ramp(peak(flex,.22),12,38)
    # Arm swings are independent of low posture, jumps and torso movement.
    side=old.unit(sh[:,0]-sh[:,1])
    up=old.unit(a-b-side*dot(a-b,side)[:,None])
    arm=norm(el-sh)+norm(wr-el)
    distal=(.78*wr+.22*el-sh)/np.maximum(arm[:,:,None],1e-6)
    for name,axis,other in [('arm_side',side,'arm_open'),('arm_up',up,'arm_alternate')]:
        u=dot(distal,axis[:,None])
        swing=sign(band(u,.38),.10,.58)*ramp(peak(u,.45)+peak(-u,.45),.38,1.02)
        v[name]=swing.sum(1)/np.maximum(1.,abs(swing).sum(1))
        v[other]=(swing[:,0]-swing[:,1])*.5
    v['knee_lift']=sign((kn[:,0,1]-kn[:,1,1])/leg,.055,.40)
    toe=dot(ft-hip,front[:,None])/leg
    extension=1-ramp(s.angle(kn-hip,ft-kn),35,84)
    k=ramp(toe,.16,.68)*extension*ramp((ft[:,:,1]-ft[:,:,1].min(1,keepdims=True))/leg,.04,.32)
    v['kick']=k[:,0]-k[:,1]
    v['step_width']=sign(band(direction(ft[:,0]-ft[:,1],left)),.035,.30)
    for name,axis in [('travel_side',left),('travel_front',front)]:
        v[name]=sign(direction(diff(avg(b,.15),.25),axis),.075,.56)*(1-v['jump'])
    v['weight_shift']=sign(hx,.04,.26)
    assert set(v)==set(names)
    x,axes=s.combine(v,base-np.degrees(theta),cfg,fps,())
    assert np.isfinite(axes).all() and np.max(abs(x))<=1.00001
    return x,base-np.degrees(theta),axes


