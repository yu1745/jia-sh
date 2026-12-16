from common import *
def freeze():
 excluded={}
 for part in ['dev','test']:
  checks=json.loads((H/(part+'_overlap.json')).read_text())
  excluded[part]=sorted({r['id'] for r in checks if r['similarity']>.88})
  print(part,len(set(r['id'] for r in checks)-set(excluded[part])),sum(r['id'] not in excluded[part] for r in checks))
 atomic(H/'exclude.json',excluded)
if __name__=='__main__':
 freeze()
 torch.set_num_threads(3)
 teacher=teacher_init();dev=dataset('dev',3)
 for name in ['m26','flip']:
  m=restore(H.parent/'scale10k/m26.pt' if name=='m26' else H/'flip.pt')
  metrics,s,ids=evaluate(m,dev,teacher)
  print(name,len(set(ids)),metrics,flush=True)
  atomic(H/(name+'_clean.json'),metrics)
  np.savez(P/(name+'_clean.npz'),metrics=s,ids=ids)
