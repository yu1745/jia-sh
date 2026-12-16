from infer import *
import zipfile
base=Path(__file__).resolve().parent
cache=base.parents[1]/'work/pure'
torch.set_num_threads(3)
a=np.load(cache/'0.npy')
m=create('long').eval()
for n in [7,240,241,480]:
 arr=np.concatenate([a,a])[:n]
 z=infer(m,arr)
 assert z.shape==((n+3)//4,32) and np.allclose(np.linalg.norm(z,axis=1),1,atol=2e-5)
 if n==240:
  with torch.no_grad():ref=F.normalize(m(torch.from_numpy(packed(a)[None]).cuda().float()/127.5-1),dim=-1)[0].cpu().numpy()
  assert np.max(abs(ref-z))<1e-4
 print(n,z.shape)
with zipfile.ZipFile(base/'pure_rgb.zip','w',zipfile.ZIP_DEFLATED) as f:
 for name in ['infer.py','pure_net.py','long.pt','INFERENCE.md']:f.write(base/name,name)
