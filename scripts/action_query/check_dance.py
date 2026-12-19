"""Integration, reproducibility, native rendering and beat continuity checks."""
from primitive_bank import spec,replay,draw,Renderer,generate,cv2,torch,dest
import dance_score as dance
import numpy as np
from collections import Counter
import json,itertools,copy
OUT=dest.parent/'dance'
SEED=711823

def audit():
    OUT.mkdir(exist_ok=True,parents=True)
    records=[];errors=[];qc=[];warnings=Counter();combo=Counter();moves={k:Counter() for k in dance.LANES}
    swap=0;worst=0;hand_deltas=[];swaps_by_style=Counter();warning_ids=[]
    for i in range(216):
        style=dance.STYLES[i%3]
        bpm=[80,96,108,120,128,134,144,160][i//3%8]
        row=dance.generate(SEED,i,mode=style,bpm=bpm,heldout=i//3%9==8,rejects=errors)
        q=row['quality'][0];p=row['plan'];lab=row['labels'][0]
        assert q['ok'] and q['unassigned_frames']==0
        assert row['motion'].shape==(1,240,87)
        assert np.isfinite(row['motion']).all()
        assert np.allclose(np.diff(lab['beat']),bpm/1800)
        assert all(len(a)==240 for a in lab.values())
        for part in p['phrases']:
            combo[tuple(part[k]['op'] for k in moves)]+=1
            for k in moves:moves[k][part[k]['op']]+=1
        warnings.update(q['warnings']);qc.append(q)
        if q['warnings']:warning_ids.append(i)
        if i//3%12==0:
            again=replay(json.loads(json.dumps(spec(row),allow_nan=False)))
            for key in ('motion','shadows'):np.testing.assert_array_equal(again[key],row[key])
            for key in lab:np.testing.assert_array_equal(again['labels'][0][key],lab[key])
        # Sample each of the three styles 12 times. Rotate tempo and include held-out bodies.
        if i//3%6 == (i//18)%6:
            other=copy.deepcopy(p)
            for part in other['phrases']:
                part['arms'].update(op='sky_wave' if part['arms']['op']!='sky_wave' else 'hip_gate',
                                    double=False,follow='both')
            b=dance.compile_plan(other,row['appearance'],False)
            if b['quality'][0]['ok']:
                alt=b['labels'][0]
                np.testing.assert_array_equal(b['motion'][:,:,10:33],row['motion'][:,:,10:33])
                for k in ('pelvis','feet','knees','roll','beat'):
                    worst=max(worst,float(abs(alt[k]-lab[k]).max()))
                hand_deltas.append(float(np.linalg.norm(alt['hands']-lab['hands'],axis=-1).mean()))
                swap+=1;swaps_by_style[style]+=1
        records.append(spec(row))
        if i%54==53:print('audited',i+1,flush=True)
    assert worst<1.e-5 and swap>=30 and min(hand_deltas)>.015
    for lane in moves:assert set(moves[lane])==set(dance.vocab('fusion',lane))
    last=None;total=0;peak=0;phase=0
    for i,r in enumerate(itertools.islice(dance.continuous(1692,'fusion',bpm=137,eights=2),32)):
        lab=r['labels'][0]
        if i==17:
            resume=next(dance.continuous(1692,'fusion',137,2,i,origin))
            np.testing.assert_array_equal(resume['motion'],r['motion'])
        origin=r['end_pose']
        if last is not None:
            for k in ('head','pelvis','feet','hands','knees'):
                peak=max(peak,float(np.linalg.norm(lab[k][0]-last[k][-1],axis=-1).max()))
            phase=max(phase,abs(float(lab['beat'][0]-last['beat'][-1])-137/1800))
        total+=len(lab['beat']);last=lab
    assert total==round(32*2*14400/137) and peak<.0001 and phase<1.e-6,(total,peak,phase)
    # Check that a forced combination and dance bridge survive the public API.
    a=generate(SEED,41,mode='kpop',forces={'arms':'hip_gate','torso':'slow_hip_sway','steps':'planted'})
    assert all(p['torso']['op']=='slow_hip_sway' for p in a['plan']['phrases'])
    b=dance.generate(SEED,3,bpm=120,eights=4,breaks={1:'hop',3:'kneel'})
    assert b['contacts']['air'].any() and np.isfinite(b['contacts']['LCalf']).any()
    random_ids=np.random.default_rng(SEED).choice(len(records),9,replace=False).tolist()
    result=dict(seed=SEED,windows=len(records),frames=len(records)*240,retries=sum(r['plan']['attempt'] for r in records),
                rejected=Counter(errors),warnings=warnings,combinations=len(combo),
                motions=moves,swap_pass=swap,swap_attempts=len(records)//6,max_swap_change=worst,
                swap_by_style=swaps_by_style,warning_ids=warning_ids,
                average_wrist_difference_m=float(np.mean(hand_deltas)),continuous_frames=total,
                max_join_m=peak,max_beat_jump_error=phase,max_anchor_drift_m=max(max(c['drift_m'] for c in q['contacts'].values()) for q in qc),
                min_surface_m=min(q['surface_min_m'] for q in qc),max_joint_deg_frame=max(q['joint_max_deg_frame'] for q in qc),review=random_ids)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')
    (OUT/'audit_scores.json').write_text(json.dumps(records,allow_nan=False),'utf8')
    print({k:v for k,v in result.items() if k!='motions'},flush=True)
    ren=Renderer(indoor=True);pics=[]
    try:
        for i in random_ids:
            a=replay(records[i]);frames=np.concatenate(list(draw(ren,a)))
            assert len(frames)==240
            seq=[]
            for j in [17,49,80,110,144,179,210]:
                img=cv2.resize(frames[j],(108,186))[:,:,::-1].copy()
                cv2.putText(img,f'{i} / {j}',(3,14),0,.38,(20,245,245),1,cv2.LINE_AA)
                seq.append(img)
            pics.append(np.hstack(seq))
        cv2.imwrite(str(OUT/'random.jpg'),np.vstack(pics))
    finally:ren.close()

if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    audit()
