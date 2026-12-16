from compare import *
@torch.no_grad()
def full():
 t=teacher()
 m=student(False);ck=torch.load(R/'student.pt',weights_only=True,map_location='cpu')
 m.load_state_dict(ck['state']);m.eval()
 old=restore(H/'best.pt').eval();codec=teacher_init()
 jobs=json.loads((R/'full.json').read_text())
 allrows=[]
 for i in range(0,len(jobs),4):
  cs=jobs[i:i+4]
  x=torch.from_numpy(np.stack([np.load(W/'distill'/'full'/f"{c['id']}.npy") for c in cs])).cuda()
  assert x.shape[1]==60
  y=targets([dict(c,start=c['start']+68) for c in cs]).cuda()
  q=t(y)
  p=encode(m,x)
  win=torch.zeros_like(p)
  base=torch.zeros_like(y)
  count=torch.zeros_like(y[:,:,:1,:1])
  w=torch.sin((torch.arange(25,device='cuda')+.5)*math.pi/25).square()
  for s in (0,7,14,21,28,35):
   xx=x[:,s:s+25].contiguous()
   win[:,s:s+25]+=encode(m,xx)*w[None,:,None]
   j,path=unpack(*old(xx.float()/127.5-1)[:2],codec)
   pose=j+path.unsqueeze(2)
   if s:
    overlap=base[:,s*4:s*4+72]/count[:,s*4:s*4+72]
    pose=pose+(overlap-pose[:,:72]).mean((1,2),keepdim=True)
   wt=w.repeat_interleave(4)[None,:,None,None]
   base[:,s*4:s*4+100]+=pose*wt;count[:,s*4:s*4+100]+=wt
  allrows.append(torch.stack([q,p,F.normalize(win,dim=-1),t(base/count)]))
 q,p,win,oldp=torch.cat(allrows,1)
 report={}
 for name,v in [('full',p),('overlap',win),('pose_overlap',oldp)]:
  scores=metrics(v,q)
  report[name]=dict(zip('cosine exact_time near_time global_exact clip_top1'.split(),scores.mean(0).tolist()))
 print(len(q),report)
 np.savez(R/'full_vectors.npz',target=q.cpu().numpy(),student=p.cpu().numpy(),overlap=win.cpu().numpy(),pose=oldp.cpu().numpy())
 (R/'full_metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':full()
