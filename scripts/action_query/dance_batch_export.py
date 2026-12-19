"""Make a portable score-only archive and exercise deterministic reconstruction."""
from dance_batch_plan import *
from zipfile import ZipFile,ZIP_DEFLATED
import argparse

def verify_sample():
    from dance_batch_motion import restore
    plan=read(OUT/'plan.json')
    queue=list(jobs(plan))
    examples=[next(j for j in queue if j['bridge']==b) for b in sorted({s['bridge'] for s in queue if s['bridge']})]
    examples+=list(np.random.default_rng(SEED+7).choice(queue,13,replace=False))
    examples+=[next(j for j in queue if j['tag']=='coverage')]
    for j in examples:
        desc,raw=restore(j,location(j,'score'))
        with np.load(location(j,'motion')) as a:
            assert set(raw)==set(a.files)
            for k,v in raw.items():np.testing.assert_array_equal(a[k],v)
    print('Restored and verified',len(examples),'windows')

def archive():
    paths=[OUT/f for f in ('plan.json','motion_audit.json','encoder.json','train_index.json',
                          'dev_index.json','test_index.json')]
    tally=read(OUT/'motion_audit.json')
    plan=read(OUT/'plan.json')
    assert tally['unique_motions']==sum(SIZES.values()) and digest(plan)==tally['schedule_sha256']
    paths.extend(location(j,'score') for j in jobs(plan))
    if (OUT/'complete.json').exists():paths.append(OUT/'complete.json')
    target=OUT/'dance_v3_scores.zip'
    tmp=target.with_suffix('.partial.zip')
    with ZipFile(tmp,'w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for p in paths:z.write(p,p.relative_to(OUT).as_posix())
        z.write(ROOT/'scripts/action_query/DANCE_BATCH.md','README.md')
    with ZipFile(tmp) as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(paths)+1 and z.testzip() is None
        assert sum(p.startswith('score/') for p in z.namelist())==4608
    tmp.replace(target)
    sha=hashlib.sha256(target.read_bytes()).hexdigest()
    (OUT/'dance_v3_scores.sha256').write_text(sha+'  '+target.name+'\n','ascii')
    print(target,target.stat().st_size)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--verify',action='store_true')
    if args.parse_args().verify:verify_sample()
    archive()
