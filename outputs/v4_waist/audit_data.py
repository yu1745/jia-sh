from grid_report import *
from collections import Counter
import csv
v=np.mean([np.load(out/'space_original'/f'336_{s}.npy') for s in [11,23,37]],axis=0)
d0=list(csv.DictReader(open(p.parent/'semantic_v4/manifest.csv',encoding='utf-8-sig')))
meta=[d0[i] for i in d['source_rows'][ix]]
for part in [slice(193,None),slice(159,193),slice(0,159)]:
 print('avatars',Counter(a['avatar'] for a in meta[part]))
 print('qc',Counter(a['flags'] for a in meta[part]))
 print('height',np.round(np.percentile([float(a['projected']) for a in meta[part]],[10,50,90]),2))
 print('states',np.round([y[part].mean(),y[part].std(),(y[part]<.1).mean()],4))
print('test point estimate')
uv=np.load(out/'space/uv.npy')[:159]
width=np.linalg.norm(uv[:,:,0]-uv[:,:,1],axis=2)
print('hip projected px',np.percentile(width[g],[10,25,50,75,90]),'share under 2 patch', (width[g]<32).mean())
print('hip displacement 4 frames',np.percentile(np.linalg.norm(uv[:,4:,:2]-uv[:,:-4,:2],axis=3)[g[:,4:]],[10,50,90]))
for tag,mask in [('narrow',width<32),('wide',width>=32),('pass',np.broadcast_to(np.array([not a['flags'] for a in meta[:159]])[:,None],h.shape)),('fail',np.broadcast_to(np.array([bool(a['flags']) for a in meta[:159]])[:,None],h.shape))]:
 if (g&mask).any():print(tag,(g&mask).sum(),metrics(v[mask][None],h[mask][None]))
print('corr mean',corr(v.mean(1),h.mean(1)),'within',corr(v-v.mean(1,keepdims=True),h-h.mean(1,keepdims=True)))
for threshold in [.1,.2,.35,.5,.65]:
 m=h>=threshold
 print('threshold',threshold,'ratio',v[m].mean()/h[m].mean(),'obs',len(np.unique(ids[:159][m.any(1)])))
print('bin 4 oracle')
for divisor in [2,4,12]:
 w=h.reshape(159,-1,divisor).mean(2).repeat(divisor,axis=1)
 print(divisor,metrics(w,h))
print('norm 4 channels')
for s in [11,23,37]:
 z=torch.load(out/f'space_original/336_{s}.pt',map_location='cpu',weights_only=True)
 print(s,z['scale'],z['proj.0.weight'].shape,torch.nn.functional.cosine_similarity(z['net.3.weight'][:-1].flatten(1),z['net.3.weight'][1:].flatten(1)))
