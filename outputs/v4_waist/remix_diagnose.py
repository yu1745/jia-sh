from remix import *
u=np.flatnonzero((qc[:,2]==0)&(qc[:,3]<10)&(qc[:,0]>=1238))
y=lab['labels'][:,:,13];g=abs(y)>=.35
for a in [pool,u]:
 ids=lab['ids'][a]
 n=g[a].sum(1)
 d=sorted([n[ids==i].sum() for i in np.unique(ids)],reverse=True)
 print('pool',len(a),len(d),sum(n),sum(n>0),np.round(np.cumsum(d)[[0,2,4,7,15]]/sum(d),3))
ix=u[:53];print('clones',np.max(abs(y[u].reshape(3,53,240)-y[ix])),np.mean([recipes[j]['theta']==recipes[k]['theta'] for j,k in zip(ix,u[53:106])]))
for name in ['competition/replay','hip1024/1024_8','remix4096/256_16_300']:
 a=np.load(H/f'{name}.npy')
 if a.ndim==3:a=a[:,:,13]
 for subset in [np.ones(53,bool),g[ix].sum(1)>=20]:
  v=a.reshape(3,53,240)[:,subset,:]
  print(name,len(v[0]),np.round(np.corrcoef(v.reshape(3,-1))[np.triu_indices(3,1)],3),np.round(abs(v[:,g[ix][subset]]).mean(1),3))
h=y[ix];hit=abs(h)>=.35
print('threshold',[(k,int((abs(h)>=k).sum())) for k in [.35,.4,.5,.65,.8]])
for stride in [2,4,6]:
 a=h.reshape(53,-1,stride).mean(2).repeat(stride,1)
 print('temporal',stride,abs(a-h)[hit].mean(),((a*h>0)&(abs(a)>=.35))[hit].mean())
ang=np.unwrap(np.load(W/'semantic_v4/all.npz')['angles'][lab['source_rows'][ix]].astype(float),axis=1,period=360)
for length in [6,12,18]:
 a=np.pad(ang,((0,0),(length//2,length//2),(0,0)),mode='edge')
 d=a[:,length:]-a[:,:-length]
 turn=(d.prod(2)>0)&(abs(d).min(2)>20)
 print('common turns',length,turn[hit].mean(),turn.mean())
print('per motion',[(int(lab['ids'][i]),int(g[i].sum())) for i in ix if g[i].sum()>=20])
