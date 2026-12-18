"""Post-selection diagnostics only. No deployment thresholds selected here."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_curve

D = Path(__file__).parent / 'restart'
data = np.load(D/'labels.npz')
ids = data['ids'][:159]
assert np.array_equal(ids, np.tile(ids[:53], 3))
y = data['strength'][:159]
h = y >= .35

def pred(name):
    return np.mean([np.load(D/name/f'{s}.npz')['test'] for s in (11,23,37)], axis=0)

def at_fpr(v):
    fp, recall, _ = roc_curve(h.ravel(), v.ravel())
    return {str(x): float(recall[fp <= x].max()) for x in [.01,.02,.05]}

def by_look(v):
    b = v >= .35
    return [dict(recall=float(p[g].mean()), fpr=float(p[~g].mean()))
            for p,g in zip(np.split(b,3), np.split(h,3))]

a = np.mean([np.load(D/'A_strength'/f'336_{s}.npy') for s in (11,23,37)],axis=0)
b = pred('B_open')
p = pred('B_phase')
q = data['phase'][:159]
g = abs(q)>=.35
span = np.ptp(y.reshape(3,53,240),axis=0)
result = dict(
    strength_motions=int(len(set(ids[h.any(1)]))),
    signed_motions=int(len(set(ids[g.any(1)]))),
    signed_frames=int(g.sum()),
    signed_hit_abs=float((abs(p[g])>=.35).mean()),
    label_span_mean=float(span.mean()), label_span_max=float(span.max()),
    label_flip=int(np.ptp(h.reshape(3,53,240).astype(int),axis=0).sum()),
    fpr_curve={k:at_fpr(v) for k,v in [('A_strength',a),('B_plain',pred('B_plain')),('B_open',b)]},
    mixed_02_04=by_look(b),
    false_frames=int(((b>=.35)&~h).sum()),
    false_frames_no_strong_window=int(((b>=.35)&~h.any(1)[:,None]).sum()))
print(result)
(D/'checks.json').write_text(json.dumps(result, indent=2))
