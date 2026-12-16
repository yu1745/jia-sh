"""One interval, one vote. No fitting. Screen space direction differs from body direction."""
from pathlib import Path
import numpy as np,csv,json,sys
H=Path(__file__).resolve().parent
A=H.parent/'manual_audit'
B=H.parent/'semantic_proto'
RULES=list(json.loads((B/'seeds_v2.json').read_text(encoding='utf8'))['rules'])
def events(root=B/'real',extra=False):
    data={n:np.load(root/f'{n}.npz') for n in ('first','second','occlusion','wide')}
    table='extra.csv' if extra else 'annotations.csv'
    with (A/table).open(encoding='utf-8-sig') as file:
        rows=list(csv.DictReader(file))
    results=[]
    for r in rows:
        act=r['action']
        if r['status']=='unknown' or r['confidence']!='high' or act not in RULES:continue
        d=data[r['source']]
        a,b=int(r['start_f']),int(r['end_f'])
        y=d['strength'][a:b,RULES.index(act)]
        p=int(r['peak_f'])-a if r['peak_f'] else 0
        win=slice(max(0,p-6),min(len(y),p+7)) if r['status']=='present' else slice(None)
        peak=float(np.abs(y[win]).max())
        sustained=bool((np.convolve((np.abs(y[win])>=.35).astype(int),[1,1,1])>=3).any())
        vertical=None
        if act=='arm_up' and r['status']=='present' and sustained:
            v=y[win]
            vertical=bool(v[np.abs(v).argmax()]*(1 if r['direction']=='up' else -1)>0)
        results.append(dict(id=r['id'],action=act,source=r['source'],subset=r['subset'],state=r['status'],stable=r['trunk']=='stable',
                            peak=round(peak,5),hit=sustained,sign_updown=vertical))
    return results
def report(rows):
    out={}
    for act in sorted(set(r['action'] for r in rows)):
        s=[r for r in rows if r['action']==act]
        def stat(sub):return [sum(r['hit'] for r in sub),len(sub)]
        pos=[r for r in s if r['state']=='present']
        neg=[r for r in s if r['state']=='absent']
        out[act]=dict(hit=stat(pos),false_alarm=stat(neg),stable_hit=stat([r for r in pos if r['stable']]),
                      pos_median=round(float(np.median([r['peak'] for r in pos])),3) if pos else None)
        if act=='arm_up':out[act]['signed_hit']=[sum(bool(r['sign_updown']) for r in pos),len(pos)]
    return out
if __name__=='__main__':
    dest=H/(sys.argv[1] if len(sys.argv)>1 else 'baseline')
    root=dest if len(sys.argv)>1 else B/'real'
    rows=events(root)
    out={group:report([r for r in rows if r['subset']==group]) for group in ('main','extra')}
    out['all']=report(rows)
    print(out['all'])
    (H/(dest.name+'_audit.json')).write_text(json.dumps(dict(summary=out,rows=rows),indent=2))
