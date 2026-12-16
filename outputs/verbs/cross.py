from eval_words import *
@torch.inference_mode()
def run():
 x=bank('test');m=Net().cuda().eval()
 m.load_state_dict(torch.load(H/'encoder3600.pt',weights_only=True))
 ids=np.load(D/'test_ids.npy');ids[:,1]+=36
 src=torch.tensor(ids[:,0],device='cuda')
 a=view(x,torch.full((len(x),),59.5,device='cuda'),'clean')
 z=torch.cat([m(v) for v in a.split(512)])
 f=F.normalize(signal(a).flatten(1))
 words=torch.load(H/'books.pt',weights_only=True)[256].cuda()
 word=(z@words.T).argmax(1)
 # Independent check on gross motion trends: 4 temporal bins of displacement for head, hands, feet and hips.
 pelvis=a[:,:,11:13].mean(2,keepdim=True)
 joints=torch.cat([(a-pelvis)[:,:,[0,9,10,15,16]],pelvis],2)
 trend=F.normalize(joints.view(len(a),4,6,6,3).mean(2).diff(dim=1).flatten(1))
 mask=src[:,None]!=src[None,:];same=mask & (word[:,None]==word[None,:])
 report={}
 def compare(label,sim):
  sim=sim.masked_fill(~mask,-torch.inf)
  near=sim.argmax(1)
  report[label]=float((trend*trend[near]).sum(1).mean())
  return near
 score=trend@trend.T
 report['random']=float(score[mask].mean())
 report['same_word']=float(score[same].mean())
 report['different_sources_same_word_pairs']=int(same.sum()/2)
 compare('raw_nearest',f@f.T)
 near=compare('embedding_nearest',z@z.T)
 # Query with a duration change. Measure whether the cross-VMD nearest neighbor stays the same.
 b=variants(x,'slow');zb=torch.cat([m(v) for v in b.split(512)])
 for name,u,v in [('trajectory',f,F.normalize(signal(b).flatten(1))),('learned',z,zb)]:
  ref=(u@u.T).masked_fill(~mask,-torch.inf).argmax(1)
  ranks=(v@u.T).masked_fill(~mask,-torch.inf).topk(5).indices
  report[name+'_stable_at_5']=float((ranks==ref[:,None]).any(1).float().mean())
 for k in [64,256,1024]:
  c=torch.load(H/'books.pt',weights_only=True)[k].cuda()
  y=(z@c.T).argmax(1)
  report[str(k)]={}
  for mode in ['slow','fast','arm','reverse']:
   r=variants(x,mode);q=torch.cat([m(v) for v in r.split(512)])
   report[str(k)][mode]=float(((q@c.T).topk(5).indices==y[:,None]).any(1).float().mean())
 print(report)
 (H/'cross.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
