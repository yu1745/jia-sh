"""Two eight-counts per 8-second window. Sample all retained scores before repeating."""
import copy,json
from functools import lru_cache
import dance_score as dance
from primitive_stream import g,rand

ROOT=g.out.parent/'dance'

@lru_cache(maxsize=2)
def retained(mode):
    from dance_matrix import SEED,cell_plan
    if mode not in ('coverage','uniform_bank'):raise ValueError(mode)
    bank=json.loads((ROOT/'cover_bank.json').read_text('utf8'))
    records=json.loads((ROOT/'cells.json').read_text('utf8'))
    ids=bank['selected' if mode=='coverage' else 'random']
    if (SEED!=bank['seed'] or len(set(ids))!=bank['count'] or len(ids)%2 or
        any(records[k]['index']!=k for k in ids)):
        raise ValueError('Rebuild dance_cover.py after changing the combination audit.')
    return [(k,cell_plan(records[k])['phrases'][0]) for k in ids]

def generate(seed,index,frames,mode,heldout=False,tries=32,rejects=None):
    if frames!=240 or index<0 or tries<1:
        raise ValueError('The selected banks are indexed 8-second windows at 30 Hz.')
    records=retained(mode)
    epoch,slot=divmod(index,len(records)//2)
    order=rand(seed,'coverage-bank',epoch).permutation(len(records))
    pair=[records[k] for k in order[slot*2:slot*2+2]]
    plan=dance.score(seed,index,'fusion',bpm=120,eights=2)
    plan['source_bank']=mode
    plan['cells']=[k for k,_ in pair]
    plan['phrases']=[dict(copy.deepcopy(p),start=120*j,end=120*(j+1)) for j,(_,p) in enumerate(pair)]
    # Keep both phrases fixed when the new actor has poor support or clearance.
    for attempt in range(tries):
        actor_seed=seed if not attempt else int(rand(seed,index,'recast',attempt).integers(2**30))
        cfg=dance.appearance(actor_seed,index,heldout)
        plan['attempt']=attempt
        row=dance.compile_plan(plan,cfg,False)
        q=row['quality'][0]
        if q['ok'] and not q['warnings']:return row
        if rejects is not None:rejects.extend(q['reasons']+q['warnings'])
    raise RuntimeError(f"No valid actor for combinations {plan['cells']} in {tries} attempts")
