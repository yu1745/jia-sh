"""One accepted procedural eight-count for every step × torso × arm combination."""
import os
if __name__=='__main__':
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
import itertools,json,time
from collections import Counter
import subprocess,sys
from pathlib import Path
import dance_score as dance
import numpy as np
from primitive_stream import g

OUT=g.out.parent/'dance'
SEED=580394

def check(item):
    idx,ops=item
    forces=dict(zip(('steps','torso','arms'),ops))
    reasons=Counter()
    for attempt in range(8):
        plan=dance.score(SEED,idx,'fusion',bpm=120,eights=1,forces=forces,attempt=attempt)
        cfg=dance.appearance(SEED,idx)
        row=dance.compile_plan(plan,cfg,False)
        q=row['quality'][0]
        if q['ok'] and not q['warnings']:
            p=plan['phrases'][0]
            assert all(p[k]['op']==op for k,op in forces.items())
            return dict(index=idx,ops=ops,attempt=attempt,body=cfg['body'],reasons=reasons,
                        peak_deg=round(float(np.max(abs(row['labels'][0]['roll']))),4),
                        min_m=q['surface_min_m'],speed=q['joint_max_deg_frame'])
        reasons.update(q['reasons']+q['warnings'])
    return dict(index=idx,ops=ops,attempt=None,body=cfg['body'],reasons=reasons)

def cell_plan(cell):
    if cell['attempt'] is None:raise ValueError('Combination did not pass')
    i=cell['index']
    ops=dict(zip(('steps','torso','arms'),cell['ops']))
    return dance.score(SEED,i,'fusion',bpm=120,eights=1,forces=ops,attempt=cell['attempt'])

def replay_cell(cell):
    return dance.compile_plan(cell_plan(cell),dance.appearance(SEED,cell['index']))

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    vocab={k:dance.vocab('fusion',k) for k in ('steps','torso','arms')}
    cells=list(enumerate(itertools.product(*vocab.values())))
    start=time.monotonic();records=[]
    if len(sys.argv)==3 and sys.argv[1]=='--part':
        part=int(sys.argv[2])
        with (OUT/f'part{part}.jsonl').open('w',encoding='utf8') as fp:
            for j,item in enumerate(cells[part::3]):
                fp.write(json.dumps(check(item),allow_nan=False)+'\n')
                if j%200==0:
                    fp.flush()
                    if not part:print(j*3,len(cells),round(time.monotonic()-start,1),flush=True)
        return
    # Each new interpreter starts with the project's entry-point path order.
    jobs=[subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--part',str(i)],
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)) for i in range(3)]
    codes=[j.wait() for j in jobs]
    if any(codes):raise RuntimeError(codes)
    for i in range(3):
        records.extend(json.loads(s) for s in (OUT/f'part{i}.jsonl').read_text('utf8').splitlines())
    records.sort(key=lambda r:r['index'])
    assert [r['index'] for r in records]==list(range(len(cells)))
    passed=[r for r in records if r['attempt'] is not None]
    result=dict(seed=SEED,vocab=vocab,cells=len(cells),accepted=len(passed),frames=120*len(passed),
                first_pass=sum(r['attempt']==0 for r in records),
                retries=sum(8 if r['attempt'] is None else r['attempt'] for r in records),
                reasons=sum((Counter(r['reasons']) for r in records),Counter()),
                worst_surface_m=min(r['min_m'] for r in passed),
                highest_deg_frame=max(r['speed'] for r in passed),
                rejected=[r['index'] for r in records if r['attempt'] is None])
    for i in np.random.default_rng(SEED).choice(len(passed),6,replace=False):
        r=passed[i];row=replay_cell(r)
        assert abs(float(np.max(abs(row['labels'][0]['roll'])))-r['peak_deg'])<.0001
    (OUT/'matrix.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')
    (OUT/'cells.json').write_text(json.dumps(records,allow_nan=False),'utf8')
    print({k:v for k,v in result.items() if k!='vocab'})

if __name__=='__main__':run()
