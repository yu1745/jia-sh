"""Reproducible coverage, rejection and continuity audit for contact scores."""
from primitive_bank import spec,replay,dest,generate,stream
import primitive_v2 as v2
import primitive_floor as floor
from collections import Counter
import itertools,json
import numpy as np

OUT=dest.parent/'primitives_v2'
SEED=725183

def endpoints(r):
    lab=r['labels'][0]
    return np.concatenate([lab[k].reshape(len(lab[k]),-1,3)
                           for k in ('pelvis','hands','feet','knees','head')],1)

def check():
    OUT.mkdir(exist_ok=True,parents=True)
    records=[];bad=[];warnings=Counter();seen=Counter();body=Counter()
    counts=Counter();frames=0;air=0;flights=0;max_drift=0.
    modes=list(v2.MODES)+['mixed','turn,tripod,lateral_jump','walk,arc,rock,forward_jump','floor']
    rng=np.random.default_rng(SEED)
    sample=rng.choice(len(modes)*8,12,replace=False).tolist()
    qa_rows=[]
    for i,op in enumerate(modes*8):
        n=(int(rng.integers(520,718)) if ',' in op or i%len(modes)==len(modes)-1
           else int(rng.integers(240,302)))
        r=generate(SEED,i,frames=n,mode=op,heldout=i//len(modes)==7,rejects=bad)
        q=r['quality'][0]
        assert q['ok'] and q['unassigned_frames']==0
        assert np.isfinite(r['motion']).all()
        assert q['surface_min_m']>=-.015
        frames+=n;air+=q['air_frames'];flights+=len(q['flights'])
        warnings.update(q['warnings']);qa_rows.append(q)
        body[r['appearance']['body']]+=1
        for key,value in q['contacts'].items():
            counts[key]+=value['frames']
            max_drift=max(max_drift,value['drift_m'])
        for p in r['plan']['phrases']:
            seen[p['op']]+=1
            seen.update(['state/'+k for t,k in p.get('knots',[])])
        if i in sample:
            other=replay(json.loads(json.dumps(spec(r),allow_nan=False)))
            for k in ['motion','shadows']:
                np.testing.assert_array_equal(other[k],r[k])
            for k,v in r['contacts'].items():
                np.testing.assert_array_equal(other['contacts'][k],v)
        records.append(spec(r))
        if i%30==29:print('checked',i+1,flush=True)
    assert set(v2.MODES)<=set(seen)
    # Chunk boundaries must preserve actor, world axes and all solved positions.
    rows=v2.continuous(SEED+1)
    prev=None;err=0.;ang=0.;total=0
    for i,r in enumerate(itertools.islice(rows,60)):
        p=endpoints(r)
        if prev is not None:
            err=max(err,float(np.max(np.linalg.norm(prev-p[0],axis=1))))
            for k in v2.QUATS:
                a=prev_frame[k:k+4].astype(float);b=r['motion'][0,0,k:k+4].astype(float)
                cos=abs(a@b)/(np.linalg.norm(a)*np.linalg.norm(b))
                ang=max(ang,float(2*np.degrees(np.arccos(np.clip(cos,-1,1)))))
        if i==29:
            resume=v2.continuous(SEED+1,start=i+1,origin=r['end_pose'])
        if i==30:np.testing.assert_array_equal(r['motion'],next(resume)['motion'])
        prev=p[-1];prev_frame=r['motion'][0,-1];total+=len(p)
    assert err<1.e-4 and ang<.1,(err,ang)
    for rank in range(3):
        data=stream(81,workers=3,rank=rank,mode='mixed')
        for idx,r in enumerate(itertools.islice(data,3)):
            assert r['plan']['index']==rank+idx*3
    for path in [['stand','table','stand'],['stand','half','forward','stand']]:
        try:floor.itinerary(path,300,rng)
        except ValueError:pass
        else:raise AssertionError(path)
    try:v2.score(0,0,95,'rock')
    except ValueError:pass
    else:raise AssertionError('unsafe short schedule accepted')
    result=dict(seed=SEED,clips=len(records),frames=frames,bodies=body,
                retries=sum(r['plan']['attempt'] for r in records),rejection_reasons=Counter(bad),
                warning_counts=warnings,events=seen,contacts=counts,flights=flights,air_frames=air,
                min_surface_m=min(q['surface_min_m'] for q in qa_rows),
                worst_surface_gap_m=max(max(q['surface_contact_max_m'].values()) for q in qa_rows),
                max_ik_m=max(q['ik_error_max_m'] for q in qa_rows),max_anchor_drift_m=max_drift,
                largest_knee_flex_deg=max(q['knee_max_deg'] for q in qa_rows),
                largest_elbow_flex_deg=max(q['elbow_max_deg'] for q in qa_rows),
                continuous=dict(frames=total,boundaries=59,max_position_error_m=err,
                                max_rotation_error_deg=ang),replay_ids=sample)
    (OUT/'scores.json').write_text(json.dumps(records,allow_nan=False),'utf8')
    (OUT/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='events'}))

if __name__=='__main__':check()
