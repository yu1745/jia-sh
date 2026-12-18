from c_score import *
def yaw(z,mat):
 return axes(decode(actions(z),torch.tensor(mat)).numpy())[...,5]
def delta(a):return wrap(a[:,6:]-a[:,:-6])
y=relabel()[test]
a=gf(np.unwrap(np.load(P/'all.npz')['angles'][data['source_rows'][test]].astype(float),axis=1,period=360),1.56,axis=1)
d=delta(a)
quiet=(abs(d)<3).all(2)
turn=(d.prod(2)>0)&(abs(d).min(2)>=20)&(abs(d).max(2)<120)&(abs(d[:,:,0]-d[:,:,1])<10)
local=(abs(d[:,:,0])>15)&(abs(d[:,:,1])<3)
print('counts',quiet.sum(),turn.sum(),local.sum())
g=d.mean(2)
report={}
for tag in ['base','control','decode_only','C','noHip','noChest','noArm','hipOnly']:
 z=torch.load(dest/(('control' if tag not in ('base','control','C') else tag)+'_pred.pt'),map_location='cpu',weights_only=True)
 mat=cmix if tag in ('C','decode_only') else mix
 mat=mat.copy()
 mat[{'noHip':[13],'noChest':[7],'noArm':[11],'hipOnly':[7,11]}.get(tag,[]),5]=0
 p=yaw(z[:159],mat);v=delta(p)
 s=yaw(z[159:167],mat)
 raw=torch.tensor(combine(z[167:].numpy(),888,np.arange(0,649,72)),dtype=torch.float32)
 real=yaw(raw,mat)
 hit=abs(y[:,:,13])>=.35
 h=z[:159,:,13].numpy()
 r=dict(new_mae=abs(wrap(p-y[:,:,39])).mean(),old_mae=abs(wrap(p-data['labels'][test,:,39])).mean(),quiet_fp=(abs(v[quiet])>=10).mean()*100,turn_err=abs(wrap(v-g)[turn]).mean(),turn_recall=((v[turn]*np.sign(g[turn]))>=10).mean()*100,local_move=abs(v[local]).mean(),synthetic_hip=np.std(s[[0,4]],axis=1).mean(),hip_mae=abs(h-y[:,:,13])[hit].mean(),hip_recall=((abs(h)>=.35)&(h*y[:,:,13]>0))[hit].mean()*100,speed=abs(wrap(np.diff(real))).mean()*30,hip2=float(raw[60,13]))
 report[tag]={k:float(v) for k,v in r.items()}
 print(tag,np.round(list(r.values()),4))
(dest/'C_metrics.json').write_text(json.dumps(report,indent=2))
