from restart_report import *
def run():
 gp.raw=C/'zoom_eval'
 ds=gp.prep(336,193)
 best=max(json.loads((D/'summary.json').read_text())['dev_selection'],key=json.loads((D/'summary.json').read_text())['dev_selection'].get)
 report={}
 for tag in dict.fromkeys(['B_strength',best,'B_dual']):
  h=labels['strength'][:159];ms={}
  for seed in seeds:
   key=tag[2:] if tag!='B_strength' else 'plain'
   m=model(key)
   f=folder(tag)/(str(seed)+'.pt' if tag!='B_strength' else f'336_{seed}.pt')
   m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
   ms[f'{key}_{seed}']=m.cuda()
  z=infer(ms,ds)
  v=np.stack(list(z.values())).mean(0)[:159]
  ref=loaded(tag).mean(0)
  np.save(D/f'{tag}_zoom.npy',v)
  direction={}
  if v.ndim==3:
   if tag=='B_dual':
    truth=labels['phase'][:159];mask=abs(truth)>=.35
    direction=dict(signed_r=float(gp.corr(v[...,1],truth)),sign_acc=float((v[...,1][mask]*truth[mask]>0).mean()))
   v=v[...,0]
  if ref.ndim==3:ref=ref[...,0]
  delta=np.percentile(paired(v,h)-paired(ref,h),[2.5,97.5],axis=0).T.tolist()
  report[tag]=dict(original=stats(ref,h),zoom=stats(v,h),delta=delta,**direction)
  print(tag,report[tag],flush=True)
 (D/'zoom.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
