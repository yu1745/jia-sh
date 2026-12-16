"""Paired counterfactuals for scorer cross-talk. These are geometry tests, not RGB examples."""
from scorer import *
t=np.arange(240)/30
pulse=np.sin(2*np.pi*t)
mid=slice(45,195)
def clip(low=0,pelvis=0,chest=0,arm=0,slide=0,front=0,travel=0,turn=0):
    def axis(a):
        u=np.deg2rad(a)+0*t
        return np.stack([np.cos(u),t*0,-np.sin(u)],1)
    j=np.zeros((len(t),17,3))
    b=np.stack([slide+t*0,.985-low+0*t,front+t*0],1)
    a=b+[0,.52,0]
    a[:,0]-=slide
    a[:,2]-=front
    for i,side in enumerate([1,-1]):
        h=b+.105*side*axis(pelvis)
        f=np.zeros_like(h)+[.105*side,0,0]
        u=old.unit(np.cross(h-f,np.array([-1.,0,0])))
        k=(h+f)*.5+u*np.sqrt(np.maximum(0,.25-.25*norm(h-f)**2))[:,None]
        j[:,11+i]=h;j[:,13+i]=k;j[:,15+i]=f
        sh=a+.195*side*axis(chest)
        ang=np.deg2rad(arm)+t*0
        d=np.stack([side*np.cos(ang),np.sin(ang),t*0],1)
        j[:,5+i]=sh;j[:,7+i]=sh+.29*d;j[:,9+i]=sh+.58*d
    j[:,:5]=a[:,None]+[0,.13,0]
    j[:,:,0]+=travel
    u=np.deg2rad(turn)+t*0
    x,z=j[:,:,0].copy(),j[:,:,2].copy()
    j[:,:,0]=x*np.cos(u[:,None])+z*np.sin(u[:,None])
    j[:,:,2]=z*np.cos(u[:,None])-x*np.sin(u[:,None])
    return j
def test():
    out={}
    def case(key,**kwargs):
        j=clip(**kwargs)
        x,h,a=score(j)
        d=dict(zip(names,x[mid].T))
        d['z']=a[mid,2];d['yaw']=a[mid,5]
        out[key]={k:round(float(abs(v).max()),5) for k,v in d.items()}
        return d
    low=case('low',low=.24)
    hip=case('hip',pelvis=30*pulse)
    both=case('low_hip',low=.24,pelvis=30*pulse)
    ch=case('low_chest',low=.24,chest=30*pulse)
    bounce=case('bounce_hip',low=.22-.065*np.sin(4*np.pi*t),pelvis=30*pulse)
    arm=case('arms',arm=70*pulse)
    combo=case('low_hip_arms',low=.24,pelvis=30*pulse,arm=70*pulse)
    down=case('drop_hold',low=.24*ramp(t,2.,2.65))
    up=case('rise',low=.24*(1-ramp(t,2.,2.65)))
    turn=case('whole_turn',turn=100*t)
    step=case('side_travel',travel=.35*t[:,None])
    slide=case('hip_slide',slide=.095*pulse,low=.12)
    circle=case('hip_circle',slide=.085*pulse,front=.085*np.cos(2*np.pi*t),low=.12)
    def peak(d,k):return abs(d[k]).max()
    assert peak(low,'level')>.4 and max(peak(low,k) for k in ('drop','rise','bounce','hip_twist'))<.01
    assert peak(hip,'hip_twist')>.70 and peak(hip,'chest_twist')<.04
    assert peak(ch,'chest_twist')>.70 and peak(ch,'hip_twist')<.04
    assert peak(both,'turn')<.01 and peak(both,'hip_twist')>.70
    assert peak(bounce,'bounce')>.60 and peak(bounce,'hip_twist')>.70
    assert peak(combo,'arm_up')>.6 and abs(combo['arm_up']-arm['arm_up']).max()<.01
    assert peak(down,'drop')>.5 and peak(down,'bounce')<.03 and peak(up,'rise')>.5
    assert peak(turn,'turn')>.25 and peak(turn,'hip_twist')<.01 and peak(turn,'chest_twist')<.01
    assert peak(step,'hip_side')<.01 and peak(step,'travel_side')>.06
    assert peak(slide,'hip_side')>.7 and peak(slide,'hip_circle')<.01 and peak(circle,'hip_circle')>.45
    assert np.corrcoef(hip['hip_twist'],pulse[mid])[0,1]>.99
    assert abs(both['z']-low['z']).max()<.01
    # Match the scorer's low-pass bandwidth before testing for duplicate yaw.
    ref=gaussian_filter1d(s.detect(clip(pelvis=30*pulse),cfg)[1],cfg['smoothing_s']*30)
    assert abs(hip['yaw']-ref[mid]).max()<.3
    out['hip']['raw_yaw_peak_error_deg']=float(abs(hip['yaw']-30*pulse[mid]).max())
    (HERE/'controls.json').write_text(json.dumps(out,indent=2))
    print(len(out),'passed, low/low+hip max Z difference',abs(both['z']-low['z']).max())
if __name__=='__main__':test()
