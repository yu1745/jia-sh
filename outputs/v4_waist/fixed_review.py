from fix_ik import *
cs=json.loads((H/'kpop_plan.json').read_text())
ys=[];rows=[]
for i,c in enumerate(cs):
 a=fixed(c);j,d,q=positions(c,a)
 if pd.checks(j,c)['flags'] or abs(q['correction']).max()>.24 or abs(np.diff(q['correction'])).max()>.075 or (audit(j)>.35).sum()>=10:continue
 y=pd.labels(j,slice(0,240),c['theta'])
 z,_=score(-1,(c,j,a))
 rows.append(i);ys.append(np.c_[y,z,np.ones_like(z)])
ys=np.array(ys,'f')
print(rows,ys.shape,flush=True)
np.savez(P/'fixed_labels.npz',rows=rows,y=ys)
rng=np.random.default_rng(20261221)
pics=[];ren=Renderer(indoor=True)
for k in range(4):
 z=abs(ys[:,:,40+k])
 for m in rng.permutation(np.flatnonzero((z>=.35).sum(1)>=5))[:2]:
  i=rows[m];c=cs[i].copy();t=int(rng.choice(np.flatnonzero(z[m]>=.35)))
  a=fixed(c);rgb=np.load(P/f'fixed{i}.npy','r')
  A=Rotation.from_quat(a[t,13:17]*[-1,-1,1,1]).as_matrix()
  c.update(theta=float(np.arctan2(-A[2,0],A[0,0])+np.pi/2),distance=2.8,aim=.95,height=.95,offset=0.,fov=44.)
  shift=a[:,10:13].copy();shift[:,1]=0
  for u in (10,53,80):a[:,u:u+3]-=shift
  side=ren.render(c,data=a)
  pic=np.hstack([rgb[t],side[max(0,t-8)],side[t],side[min(239,t+8)]])
  cv.putText(pic,f'{i} {names[k]} {ys[m,t,40+k]:.2f}',(5,32),0,1,(255,0,0),2)
  pics.append(cv.resize(pic,(448,192)))
cv.imwrite(str(H/'fixed_review.jpg'),np.vstack(pics)[:,:,::-1])
