"""Overlapping, continuous isolation targets. Geometry is used offline only."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
HERE=Path(__file__).resolve().parent
W=HERE.parents[1]/'work'
P=W/'semantic_v3'
P.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent/'semantic_proto'))
import teacher as old
s=old.seed
ramp=s.smoothstep
dot=s.dot
norm=s.norm
zero=[0]*6
# x forward, y left, z up, roll, pitch, yaw. Context channels with zero mix
# supervise the token but don't re-add the same movement to the decoder.
rules={
'chest_side':('侧顶胸',[0,.58,0,-18,0,0]),
'side_reach':('侧伸展',[0,.32,0,-9,0,0]),
'hip_side':('侧送胯',[0,.60,0,9,0,0]),
'level':('屈膝低位',[0,0,-.55,0,0,0]),
'bend':('前屈',[.24,0,-.36,0,71,0]),
'arch':('后仰',[-.22,0,-.27,0,-63,0]),
'chest_front':('挺胸',[.50,0,0,0,-14,0]),
'chest_twist':('扭胸',[0,0,0,0,0,32]),
'jump':('腾空',[0,0,.84,0,0,0]),
'jump_side':('横跳',[0,.92,0,-9,0,0]),
'turn':('整体转身',zero),
'arm_side':('横摆臂',[0,.34,0,-9,0,8]),
'arm_up':('纵摆臂',[0,0,.28,0,-9,0]),
'hip_twist':('水平扭胯',[0,0,0,0,0,36]),
'hip_front':('前后送胯',[.48,0,0,0,-7,0]),
'hip_hike':('单侧提胯',[0,0,0,12,0,0]),
'hip_circle':('绕胯',zero),
'hip_hit':('侧弹胯',zero),
'drop':('下沉过程',[0,0,-.12,0,0,0]),
'rise':('起身过程',[0,0,.12,0,0,0]),
'bounce':('屈膝律动',[0,0,.16,0,0,0]),
'shoulder_tilt':('单侧提肩',[0,0,0,-8,0,0]),
'chest_circle':('绕胸',zero),
'arm_open':('展臂收臂',zero),
'arm_alternate':('交替举臂',zero),
'knee_lift':('交替抬膝',zero),
'kick':('前踢腿',zero),
'step_width':('开合步',zero),
'travel_side':('横移',[0,.32,0,0,0,0]),
'travel_front':('前后移动',[.32,0,0,0,0,0]),
'weight_shift':('侧向重心偏移',zero),
'body_wave':('胸胯前后波动',zero),
}
unsigned={'level','bend','arch','chest_front','jump','drop','rise'}
names=list(rules)
K=len(names)
cfg=old.config()
cfg['version']=3
cfg['rules']={k:dict(label=v[0],mix=v[1],minimum=0 if k in unsigned else -1) for k,v in rules.items()}
mix=np.float32([v[1] for v in rules.values()])
limits=np.float32([v['minimum'] for v in cfg['rules'].values()])
def score(j,fps=30,theta=0.):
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
    j=avg(np.asarray(j,float),.035)
    sh,el,wr,hip,kn,ft=[j[:,i:i+2] for i in range(5,17,2)]
    a,b,p=sh.mean(1),hip.mean(1),ft.mean(1)
    leg=np.median(norm(kn-hip)+norm(ft-kn))
    sy=np.degrees(avg(s.heading(sh[:,0]-sh[:,1]),.052))
    rel=(sy-h+180)%360-180
    # Allocate relative rotation according to motion energy, not joint angle alone.
    def energy(x):return avg(abs(diff(x,.10))+.4*abs(band(x)),.24)
    eh,es=energy(h),energy(sy)
    share=(eh+.25)/(eh+es+.5)
    valid=1-ramp(abs(rel),85,135)
    local=rel*valid
    pelvis=-local*share
    chest=local*(1-share)
    base=h-pelvis
    yaw=np.radians(base)
    left=np.stack([np.cos(yaw),yaw*0,-np.sin(yaw)],1)
    front=np.stack([np.sin(yaw),yaw*0,np.cos(yaw)],1)
    v['hip_twist']=np.clip(pelvis/36,-1,1)
    v['chest_twist']=np.clip(chest/36,-1,1)
    v['turn']=sign(diff(base,.28),20,105)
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

def pack():
    jobs=json.loads((W/'semantic_proto/jobs.json').read_text())
    olddata=np.load(W/'semantic_proto/labels.npz')
    ids,idx=olddata['ids'],olddata['idx']
    assert np.array_equal(ids,[c['id'] for c in jobs])
    assert not set(ids[:1764])&set(ids[1764:]) and not set(ids[1764:1806])&set(ids[1806:])
    y=np.zeros((len(ids),240,K+8),'f')
    for i,c in enumerate(jobs[:1871]):
        k,f=c['id'],c['start']
        lo=max(0,f-90)
        j=np.memmap(W/f'sixh/motion/{k}.bin','f','r').reshape(-1,17,3)[lo:f+330]*np.array([1.,1.,-1.])
        x,h,axes=score(j,theta=c['theta'])
        h=np.radians(h)
        y[i]=np.column_stack([x,np.sin(h),np.cos(h),axes])[f-lo:f-lo+240]
    assert np.array_equal(ids[1871:],np.tile(ids[1806:1871],2))
    y[1871:]=np.tile(y[1806:1871],(2,1,1))
    np.savez(P/'labels.npz',labels=y,ids=ids,idx=idx,names=names)
    (HERE/'seeds_v3.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    for k,f in zip(names,(abs(y[:1764,:,:K])>=.35).mean((0,1))):print(k,round(f*100,3))
    # Independent EMOKINE evaluation only. No facial landmarks on this rig.
    m=np.load(W/'motion_bridge/emokine.npz')
    paired=[]
    for j,valid in zip(m['j'],m['valid']):
        z=np.zeros((240,17,3))
        z[:,5:]=j
        z[:,:5]=j[:,:2].mean(1,keepdims=True)
        a,b=np.flatnonzero(valid)[[0,-1]]
        z[:a]=z[a];z[b+1:]=z[b]
        x,h,axes=score(z)
        paired.append(np.column_stack([x,h,axes]))
    np.savez(P/'paired_labels.npz',y=np.float32(paired),valid=m['valid'],keys=m['keys'],seq=m['seq'],names=names)
if __name__=='__main__':pack()
