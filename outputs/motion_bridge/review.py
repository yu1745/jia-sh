"""Generate an offline reader from the reviewed local sources and the held-out prediction files."""
from pathlib import Path
import numpy as np,csv,json
H=Path(__file__).resolve().parent
P=H.parents[1]/'work/motion_bridge'
A=H.parent/'manual_audit'
B=H.parent/'semantic_proto'
rules=list(json.loads((B/'seeds_v2.json').read_text(encoding='utf-8'))['rules'])
signals={}
for key in ('first','second','occlusion','wide'):
    series=[]
    for folder in (B/'real',P/'probe_rgb_pseudo_125_balanced',P/'audit_two_d',P/'arms_pca_paired'):
        s=np.load(folder/f'{key}.npz')['strength']
        series.append(np.rint(np.abs(s.T)*1000).astype('i').tolist())
    signals[key]=series
rows=[]
for file in ['annotations.csv','extra.csv']:
    with (A/file).open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            for k in ('start_f','end_f','peak_f'):r[k]=int(r[k]) if r[k] else None
            rows.append(r)
assert len(rows)==342
(H/'review_data.js').write_text('const DATA='+json.dumps(dict(rows=rows,signals=signals,rules=rules),ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf8')
