from score_waist import *
sys.path.insert(0,str(H.parent/'semantic_v4'))
from isolation import isolation,cfg
from sklearn.metrics import average_precision_score
from scipy.ndimage import gaussian_filter1d
import hashlib
q=np.loadtxt(H/'quarantine.csv',delimiter=',')
ok=(q[:,2]==0)&(q[:,3]<10)
ix=np.r_[np.flatnonzero(ok[1238:])+1238,np.flatnonzero(ok[1196:1238])+1196,np.flatnonzero(ok[:1196])]
dest=H/'vit_probe'
assert np.array_equal(q[:,1],lab['ids']) and lab['names'][13]=='hip_twist'
def label(j):
 return gf(np.clip(isolation(gf(j,1.05,axis=0,mode='nearest'),30)[0]/36,-1,1),30*cfg['smoothing_s'],mode='nearest')
def actual(i):
 c=recipes[i];key=c['wear']
 if key not in rigs:rigs[key]=Rig(W/'rocket'/(key+'.glb'))
 r=rigs[key];idx={r.names[j]:i for i,j in enumerate(r.joints)}
 keys=[s+part for part in ('UpperArm','Thigh') for s in 'LR']
 loc=np.array([np.r_[r.orig[k],1.] for k in keys])
 a=motion(c);mat=r.matrices(a)
 j=np.zeros((240,17,3))
 j[:,[5,6,11,12]]=np.einsum('ji,tjik->tjk',loc,mat[:,[idx[k] for k in keys],:,:3])
 return label(j),hashlib.sha256(a[:,13:25].tobytes()).hexdigest()
t=lab['labels'][ix,:,13];y=abs(t);ids=lab['ids'][ix]
print('smoothing',cfg['smoothing_s'])
duration=lambda a:np.diff(np.flatnonzero(np.diff(np.r_[False,a,False])) .reshape(-1,2),axis=1).flatten()
print('synthetic fixed 25 deg sinusoid, 90th pct and max')
for hz in [.25,.5,1,1.5,2,2.5,3,4]:
 j=np.zeros((600,17,3));w=np.deg2rad(25*np.sin(2*np.pi*hz*np.arange(600)/30))
 j[:,5,0]=.3;j[:,11,0]=.2*np.cos(w);j[:,11,2]=-.2*np.sin(w)
 v=abs(label(j)[100:-100]);print(hz,np.round([np.percentile(v,90),v.max(),(v>=.35).mean()],3))
print('test dev train')
parts=[slice(0,159),slice(159,193),slice(193,None)]
for s in parts:
 h=y[s];strong=h>=.35
 runs=np.concatenate([duration(a) for a in strong]);print(len(h),len(np.unique(ids[s])),strong.sum(),strong.mean(),len(np.unique(ids[s][strong.any(1)])),len(runs),np.percentile(runs,[25,50,75,90]),np.mean(runs<12),np.sum(runs[runs<12])/runs.sum())
 print('train bins',np.histogram(h,[0,.1,.2,.35,.5,.65,1.01])[0])
print('samples with >.3 support gap',(q[ix,4]>.3).sum())
v=np.mean([np.load(dest/'space_original'/f'336_{s}.npy') for s in [11,23,37]],axis=0)
h=y[:159];a=h>=.35
print('target mean/std, pred mean/std, mse contribution',h.mean(),h.std(),v.mean(),v.std(),((v-h)**2)[a].sum()/((v-h)**2).sum())
print('threshold .35, rank same count, calibrated on dev prevalence only')
for cut in [.35,np.quantile(v,1-a.mean()),np.quantile(v,1-(y[159:193]>=.35).mean())]:
 b=v>=cut;print(cut,b.sum(),a[b].mean(),b[a].mean())
print('lag curve')
for delta in range(-10,11):
 z=np.roll(v,delta,axis=1)[:,10:-10];print(delta,round(np.corrcoef(h[:,10:-10].ravel(),z.ravel())[0,1],4))
print('per-phase',[(round(float(np.corrcoef(h[:,i::4].ravel(),v[:,i::4].ravel())[0,1]),3),round(float(v[:,i::4].mean()),3)) for i in range(4)])
print('argmax and peak timing')
sel=a.sum(1)>=20
print(sel.sum(),h[sel].max(1).mean(),v[sel].max(1).mean(),v[sel][np.arange(sel.sum()),h[sel].argmax(1)].mean())
for radius in [0,2,4,8]:
 from scipy.ndimage import maximum_filter1d
 print(radius,(maximum_filter1d(v,2*radius+1,axis=1)[a]>=.35).mean())
print('mean square baseline vs actual',((h-y[193:].mean())**2).mean(),((h-v)**2).mean())
print('checking all rigs')
yy,hashes=zip(*(actual(i) for i in ix));yy=np.array(yy);hashes=np.array(hashes)
for s in parts:
 g=abs(t[s])>=.35;pred=abs(yy[s])>=.35
 print('native vs cached',np.corrcoef(yy[s].ravel(),t[s].ravel())[0,1],abs(yy[s]-t[s]).mean(),abs(yy[s]-t[s]).max(),(g!=pred).sum(),g.sum())
print('same torso across test/train',len(set(hashes[:159])&set(hashes[193:])))
