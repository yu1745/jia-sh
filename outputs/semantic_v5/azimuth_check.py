"""Audit camera relabeling, frame memberships and repeat-control ordering before evaluation."""
from azimuth import *
from clean import row
from network import torch,decode,target
from collections import Counter
import cv2
orig=np.load(P/'extra.npz')
x=np.load(P/'azimuth.npz')
ob=np.load(P/'oblique.npz')
ref=np.load(W/'semantic_v4/labels.npz')
cs=json.loads((H/'azimuth.json').read_text())
test=json.loads((H/'oblique.json').read_text())
assert len(cs)==len(x['ids'])==192 and len(test)==65
assert np.array_equal(x['ids'],orig['ids'][x['source']])
assert np.array_equal(ob['ids'],ref['ids'][int(ref['dev_end']):][:65])
assert not set(x['ids'])&set(ref['ids'][int(ref['train_end']):])
assert np.array_equal(x['labels'][:,:,:32],orig['labels'][x['source'],:,:32])
angles=np.rad2deg([c['theta'] for c in cs])%360
summary=dict(bins30=np.histogram(angles,np.linspace(0,360,13))[0].tolist(),
    multiplicities=dict(Counter(Counter(x['source']).values())),seed=10838)
assert min(summary['bins30'])>0
for tag,data in [('azimuth',x),('oblique',ob)]:
    y=torch.from_numpy(data['labels'])
    e=(decode(y[:,:,:34],torch.tensor(mix))-target(y)).abs().max()
    assert e<1e-4
    summary[tag]=dict(axes_max_error=float(e),strong_turn_frames=int((abs(data['labels'][:,:,10])>=.35).sum()))
# Reapply the scoring program to actual V4 held-out pre/post roll under the new theta.
worst=0.
for c,i,t in zip(test,ref['source_rows'][int(ref['dev_end']):],ob['labels']):
    with np.load(W/f'semantic_v4/rig/{i}.npz') as r:
        j=r['j'].astype(float);k=int(r['offset'])
    sl=slice(k,k+240)
    v,h,a=score(j,theta=c['theta'],visible=sl)
    truth=np.column_stack([v,np.sin(np.radians(h)),np.cos(np.radians(h)),a])[sl]
    err=abs(truth-t)
    err[:,39]=abs((err[:,39]+180)%360-180)
    worst=max(worst,float(err.max()))
summary['replay_max']=worst
assert worst<.001
(H/'azimuth_check.json').write_text(json.dumps(summary,indent=2))
print(summary)
folder=P/'az_render'
rows=[]
for i in [1,2,3]:
    a=cv2.imread(str(folder/f'azimuth{i}.jpg'))
    pad=np.full((a.shape[0],95,3),34,np.uint8)
    cv2.putText(pad,f"{np.degrees(cs[i]['theta']):+.0f} deg",(6,100),cv2.FONT_HERSHEY_SIMPLEX,.51,(215,235,235),1,cv2.LINE_AA)
    rows.append(np.hstack([pad,a]))
cv2.imwrite(str(H/'azimuth_sample.jpg'),np.vstack(rows))
