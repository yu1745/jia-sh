from restart_labels import *
def run():
 a=np.load(D/'labels.npz')['strength']
 h=a[:159]>=.35;g=a[159:193]>=.35
 z={}
 for k in ['plain','weighted','open','track','dual']:
  d=[np.load(D/f'B_{k}/{i}.npz') for i in [11,23,37]]
  def val(key):
   v=np.mean([v[key] for v in d],axis=0)
   return v[...,0] if v.ndim==3 else v
  dv=val('dev');v=val('test')
  z[k]={}
  for rate in [.01,.02,.05]:
   tau=float(np.quantile(dv[~g],1-rate));b=v>=tau
   z[k][str(rate)]=dict(cut=tau,precision=float(h[b].mean()) if b.any() else 0,recall=float(b[h].mean()),fp=float(b[~h].mean()),f1=float(2*(b&h).sum()/(b.sum()+h.sum())))
  print(k,z[k]['0.02'])
 (D/'thresholds.json').write_text(json.dumps(z,indent=2))
if __name__=='__main__':run()
