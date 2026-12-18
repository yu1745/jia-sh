from augment import *
rng=np.random.default_rng(411)
folder=P/'dual'
pics=[];rows=[]
ren=Renderer(indoor=True)
for i in range(40):
 kind=i%4
 ix=int(rng.choice([9,13,16,24,22,23] if i<32 else [1,3,10,26]))
 c=cs[ix].copy()
 if i>=32:c['wear']='07' if i<36 else '09'
 a=fixed(c);t=np.arange(240)/30
 period=rng.uniform(.85,1.65)
 wave=np.sin(2*np.pi*t/period+rng.random()*6+.35*np.sin(3*t))
 peak=(.5+.5*wave)**1.4
 twist=wave*rng.uniform(22,34) if kind in (0,3) else wave*0
 lean=peak*rng.uniform(49,58) if kind==1 else (peak*27 if kind==2 else (12+10*np.cos(t*4) if kind==3 else 0*t))
 pitch=peak*26 if kind==2 else lean*.42
 a[:,10:13]=0
 a[:,11]=(-.04-(.085 if kind==2 else .025)*peak-(.09 if kind==3 else 0))/.105
 a[:,12]=(.165*peak if kind==2 else .0019*lean)/.105
 def quat(k,axis,x):
  a[:,k:k+4]=Rotation.from_euler(axis,x[:,None],degrees=True).as_quat()*sign
 quat(13,'y',twist);quat(17,'x',lean);quat(21,'x',-lean*.17)
 a[:,13:17]=(Rotation.from_quat(a[:,13:17]*sign)*Rotation.from_euler('x',pitch[:,None],degrees=True)).as_quat()*sign
 spread=rng.uniform(.02,.13)
 for k,s in [(53,1),(80,-1)]:
  a[:,k:k+3]=[s*spread/.105,0,0]
  for col in (k-4,k+3):a[:,col:col+4]=[0,0,0,1]
 c.update(theta=float(rng.uniform(-2.9,2.9) if i<32 else [.12,1.4,-1.2,2.7][kind]),distance=3.25,aim=.95,height=.95,offset=0.,fov=44.)
 j,_,qc=positions(c,a)
 z,_=score(-1,(c,j,a))
 y=np.c_[pd.labels(j,slice(0,240),c['theta']),z,np.ones_like(z)].astype('f')
 gap=float(audit(j).max());slip=float(np.linalg.norm(np.diff(j[:,15:17][:,:,[0,2]],axis=0),axis=-1).max())
 flags=pd.checks(j,c)['flags']
 rgb=ren.render(c,data=a)
 np.save(folder/f's{i}.npy',rgb)
 np.save(folder/f'y{i}.npy',y)
 row=[i,ix,gap,slip,flags,(abs(y[:,[13,4,42,41]])>=.35).sum(0).tolist()]
 rows.append(row);print(row,flush=True)
 f=int(np.argmax(wave[:150]));pic=cv.resize(rgb[f],(88,151))
 cv.putText(pic,str(i),(3,16),0,.48,(255,0,0),1)
 pics.append(pic)
cv.imwrite(str(out/'synth.jpg'),np.vstack([np.hstack(pics[n:n+8]) for n in range(0,40,8)])[:,:,::-1])
(out/'synth.json').write_text(json.dumps(rows))
