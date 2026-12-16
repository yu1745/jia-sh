"""Only compare signed decisions for model outputs expressed in screen coordinates."""
from pathlib import Path
import numpy as np,csv,json
H=Path(__file__).resolve().parent
P=H.parents[1]/'work/motion_bridge'
def audit(name,table,act):
    with (H.parent/'manual_audit'/table).open(encoding='utf-8-sig') as file:
        rows=[r for r in csv.DictReader(file) if r['action']==act and r['confidence']=='high' and r['status']=='present' and r['direction']!='opposing']
    items=[]
    for r in rows:
        a,b,p=map(int,[r['start_f'],r['end_f'],r['peak_f']])
        u=max(a,p-6);v=min(b,p+7)
        y=np.load(P/name/(r['source']+'.npz'))['strength'][u:v,11 if act=='arm_side' else 12]
        sign=1 if r['direction'] in ('screen_right','up') else -1
        d=y*sign
        def sustained(x):return bool((np.convolve((x>=.35).astype(int),[1,1,1])>=3).any())
        items.append(dict(id=r['id'],same=sustained(d),opposite=sustained(-d),stable=r['trunk']=='stable'))
    return dict(count=len(items),correct=sum(r['same'] for r in items),opposite=sum(r['opposite'] for r in items),both=sum(r['same'] and r['opposite'] for r in items),items=items)
out={}
for name in ['audit_two_d','arms_paired','arms_pca_synth','arms_pca_paired','arms_pca_wrong']:
    out[name]={k:audit(name,table,act) for k,table,act in [('side','annotations.csv','arm_side'),('up','annotations.csv','arm_up'),('extra','extra.csv','arm_side')]}
    print(name,[(k,r['correct'],r['opposite'],r['both'],r['count']) for k,r in out[name].items()])
(H/'signed_events.json').write_text(json.dumps(out,indent=2))
