from probe_eval import *
def verify(final=False):
 checks={}
 t=detail(gt)
 assert np.all(t['ae']==0) and np.all(t['mm']==0)
 assert sum(t['ng'])==99 and t['mv'].sum()==672 and t['quiet'].sum()==1296
 assert np.array_equal(t['tp'],t['ng']) and np.array_equal(t['hit'],t['mv']) and t['fp'].sum()==0
 # Verify angle conventions and the supplied rotation sign on perfect sin/cos predictions.
 s=detail(angles(np.stack([-gt[:,:,5],gt[:,:,11],-gt[:,:,2]],-1)))
 assert s['ae'].sum()/s['frames'].sum()<.001
 assert s['tp'].sum()==99
 y=np.load(W/'jepa/followup/targets.npy')
 a=np.load(W/'axes32/rgb.npz')
 assert np.array_equal(a['test_ids'],ids)
 assert np.array_equal(a['test'],gt[:65])
 assert np.array_equal(a['y'][a['dev']],y[1764:1806])
 assert np.allclose(a['y'][~a['dev']],y[:sum(~a['dev'])])
 assert not set(a['train_ids'])&set(ids)
 checks.update(actions=len(ids),moves=int(t['mv'].sum()),quiet=int(t['quiet'].sum()),events=int(t['ng'].sum()),back_frames=int(t['b'].sum()),front_frames=int(t['f'].sum()))
 for n in names:
  prev=np.load(W/f'jepa/followup/{n}.npy').astype('f')
  now=np.load(U/f'{n}_token.npy').astype('f')
  def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
  c=(unit(prev)*unit(now)).sum(-1).mean(1)
  assert c.min()>.999
  checks[n+'_token_min']=float(c.min())
  for layer in parts:
   if layer=='joint' or (n=='resnet' and layer in ('axial','ordered')):continue
   for seed in seeds:
    tag=f'{n}_{layer}_{seed}'
    if not (L/(tag+'.npz')).exists():
     assert not final,tag
     continue
    meta=json.loads((L/(tag+'.json')).read_text())
    assert meta['history'][-1]['step']==1500
    assert (L/(tag+'.pt')).exists()
    z=np.load(L/(tag+'.npz'))['pred']
    assert z.shape==(237,240,3) and np.isfinite(z).all() and (z[:,0,2]==0).all()
 if final:assert len(list(U.glob('vj*.npy')))==2001
 checks['done']=final
 checks['fits']=len(list(L.glob('*.pt')))
 print(checks)
 (L/'checks.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':
 import sys
 verify('--final' in sys.argv)


