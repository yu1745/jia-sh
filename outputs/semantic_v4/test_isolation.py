"""Paired counterfactuals for scorer cross-talk. These are geometry tests, not RGB examples."""
from isolation import *
from controls import clip,t,pulse,mid
import json
HERE=Path(__file__).resolve().parent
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
    ref=s.detect(clip(pelvis=30*pulse),cfg)[1]
    assert abs(hip['yaw']-ref[mid]).max()<.01
    fixed=case('fixed_hip',pelvis=25,chest=22*pulse)
    locked=case('fixed_chest',pelvis=26*pulse,chest=-18)
    held=case('held_offset',pelvis=31,chest=-32)
    opposite=case('opposing',pelvis=25*pulse,chest=-25*pulse)
    mirror=case('mirror',pelvis=-30*pulse)
    aligned=case('turn_offset',turn=100*t,pelvis=21,chest=-18)
    wrapped=case('wrap',turn=179,pelvis=30*pulse)
    delayed=case('phase_shifted',pelvis=30*pulse,chest=30*np.cos(2*np.pi*t))
    still=case('turn_then_hold',pelvis=40*ramp(t,2.,2.55))
    assert peak(fixed,'hip_twist')<.001 and peak(fixed,'chest_twist')>.45
    assert peak(locked,'chest_twist')<.001 and peak(locked,'hip_twist')>.55
    for d in [held,aligned]:
        assert max(peak(d,'hip_twist'),peak(d,'chest_twist'))<.001
    assert peak(aligned,'turn')>.25
    assert peak(opposite,'hip_twist')>.5 and peak(opposite,'chest_twist')>.5
    assert abs(opposite['hip_twist']+opposite['chest_twist']).max()<.001
    assert abs(hip['hip_twist']+mirror['hip_twist']).max()<.001
    assert abs(hip['hip_twist']-wrapped['hip_twist']).max()<.001
    assert np.max(abs(still['hip_twist'][-60:]))<.001
    assert np.any(delayed['hip_twist']*delayed['chest_twist']>.01)
    assert np.any(delayed['hip_twist']*delayed['chest_twist']<-.01)
    (HERE/'controls.json').write_text(json.dumps(out,indent=2))
    print(len(out),'geometry tests passed')
if __name__=='__main__':test()
