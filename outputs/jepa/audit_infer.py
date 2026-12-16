from infer_stride import *
import subprocess
B=J/'audit';B.mkdir(exist_ok=True)
@torch.inference_mode()
def synth():
 a=np.load(W/'axes32/rgb.npz')
 out=dict(ids=a['test_ids'],truth=a['test'])
 net=restore_head('k6_space')[0]
 base=head('joint/e2e').eval()
 cache=np.load(D/'predictions.npz')
 for j,tag in enumerate(['full','full02','full04']):
  z=torch.tensor(cache[tag],device='cuda').view(65,60,32).half().float()
  for name in ['resnet','k6_space']:
   if name=='resnet':p,r=base(z)
   else:
    x=arrays(range(42+j*65,107+j*65),6,True)
    p,r=[torch.cat(items) for items in zip(*[net(b.cuda())[1:] for b in x.split(4)])]
   out[name+str(j)]=torch.cat([p,ortho(r).flatten(2)],2).cpu().numpy()
 np.savez(B/'synthetic.npz',**out)
 print('synth done',flush=True)
@torch.inference_mode()
def real():
 pack=models('k6_space')
 net=create('long').eval()
 net.load_state_dict(torch.load(D/'e2e/encoder.pt',weights_only=True,map_location='cpu')['state'])
 dec=head('joint/e2e').eval()
 for src in sorted(O.glob('BV*.mp4')):
  wide='BV1rRh' in src.name
  out=B/(src.stem+'.npz')
  if out.exists():continue
  vf=('crop=360:480:246:0,pad=360:640:0:0:color=0x808080,' if wide else '')+'scale=216:384:flags=area,pad=224:384:4:0:color=0x808080'
  pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-i',str(src),'-vf',vf,'-pix_fmt','rgb24','-f','rawvideo','-'],stdout=subprocess.PIPE)
  data=[];k=0;t=time.time();x=np.empty((240,384,224,3),np.uint8)
  while True:
   n=240 if k==0 else (30 if wide else 6)
   buf=pipe.stdout.read(n*x[0].nbytes)
   if len(buf)<n*x[0].nbytes:break
   if k:x[:-n]=x[n:]
   x[-n:]=np.frombuffer(buf,np.uint8).reshape(-1,384,224,3)
   p,r,_=one(pack,x)
   small=F.avg_pool2d(torch.from_numpy(x).cuda().permute(0,3,1,2).float(),2).round().byte()
   z=encode(net,small.view(60,4,3,192,112).permute(0,3,4,1,2).reshape(1,60,192,112,12))
   q,s=dec(z)
   data.append(np.stack([np.c_[q[0].cpu().numpy(),ortho(s)[0].flatten(1).cpu().numpy()],np.c_[p,r.reshape(240,9)]]))
   if k%300==0:print(src.stem,k,len(data),time.time()-t,flush=True)
   k+=30 if wide else 6
  assert pipe.wait()==0 and len(data)>10
  np.savez(out,pred=np.stack(data),starts=np.arange(len(data))*(30 if wide else 6))
if __name__=='__main__':
 synth()
 real()
