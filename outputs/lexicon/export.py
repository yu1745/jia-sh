from refine import *
@torch.no_grad()
def main():
 m=torch.load(H/'refined.pt',map_location='cuda',weights_only=True)
 bank={}
 for part in ['train','dev','test']:
  data=torch.from_numpy(np.load(P/(part+'.npy')))
  ids=np.load(P/(part+'_ids.npy'))
  t=torch.cat([pack(inputs(x.cuda()),m) for x in data.split(512)]).view(len(ids),30,8).short().cpu().numpy()
  np.savez_compressed(H/('tokens_'+part+'.npz'),vmd_start=ids,tokens=t)
  bank[part]=t
  if part=='train':
   keys=ids[:,0]
   stats=[]
   for i,k in enumerate([512]+[256]*7):
    a=t[:,:,i].astype('int64')
    n=np.bincount(a.ravel(),minlength=k)
    unique=np.unique(keys[:,None]*k+a)
    reach=np.bincount(unique%k,minlength=k)
    p=n[n>0]/n.sum()
    stats.append(dict(used=int((n>0).sum()),capacity=k,perplexity=float(np.exp(-(p*np.log(p)).sum())),median_vmd=int(np.median(reach)),in10=float(np.mean(reach>=10)),adjacent_repeat=float((a[:,1:]==a[:,:-1]).mean())))
 print(stats)
 for i in range(8):
  a,b=[bank[s][:,:,i].astype('int64') for s in ['train','test']]
  def triples(a):return a[:,:-2]*512**2+a[:,1:-1]*512+a[:,2:]
  stats[i]['triple_seen']=float(np.isin(triples(b),np.unique(triples(a)),kind='sort').mean())
 (H/'refined_usage.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
