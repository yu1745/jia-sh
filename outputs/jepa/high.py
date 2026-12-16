from train_video import *
from decoder import Decoder
from safetensors.torch import load_file
import inspect,subprocess
R=J/'hi';R.mkdir(exist_ok=True)
sys.path.insert(0,str(O/'pure'))
import render8 as renderer
def render(cs,save,workers=1):
 r=renderer
 def build(mode):
  r.new=False;r.build(mode)
  p=r.renderer.P
  js=(p/'pure.js').read_text(encoding='utf8')
  assert 'L=108,A=192' in js
  js=js.replace('L=108,A=192','L=216,A=384').replace('2160','4320').replace('2304','4608')
  js=js.replace("let key=$('wear').value","let key=window.hiWear||$('wear').value").replace("$('wear').value=wear;","window.hiWear=wear;$('wear').value=wear;")
  (p/'hi.js').write_text(js,encoding='utf8')
  s=(p/'pure.cjs').read_text().replace('pure.js','hi.js').replace('pure.html','hi.html')
  s=s.replace("['01','07','08'].map","['01','07','08','03','05','09','02','04'].map")
  (p/'hi.cjs').write_text(s)
  subprocess.run(['node',str(p/'hi.cjs')],cwd=W,check=True)
 def convert(buf):
  x=np.frombuffer(buf,np.uint8).reshape(4608,4320,4)[::-1,:,:3].reshape(12,384,20,216,3).transpose(0,2,1,3,4)
  a=np.full((12,20,384,224,3),127,np.uint8)
  a[:,:,:,4:220]=x
  return a.reshape(240,384,224,3)
 jobs=[]
 for i,c in enumerate(cs):
  k=c['bank']
  if k in ['full02','full04']:c=dict(c,actual=k[-2:],black=False,sleeve='0',pants='0')
  jobs.append(dict(c,seed=9800000+i,wear=c.get('actual',c['wear'])))
 env=dict(r.env,build=build,convert=convert)
 exec(inspect.getsource(r.stream.render).replace('1440*2560','4320*4608').replace('page.html','hi.html').replace('timeout=40','timeout=300'),env)
 return env['render'](jobs,save,workers)
def init():
 torch.manual_seed(366)
 core=backbone()
 core.blocks[8:].float().requires_grad_(True)
 core.norms_block[-1].float().requires_grad_(True)
 # Reload FP32 weights in trainable layers.
 core.load_state_dict(load_file(str(P/'model.safetensors')),strict=True)
 ck=torch.load(J/'joint.pt',map_location='cpu',weights_only=True)
 v=Adapter().cuda().to(memory_format=torch.channels_last);v.load_state_dict(ck['adapter'])
 h=Decoder(288,6).cuda();h.load_state_dict(ck['decoder'])
 return core,v,h
def dense(core,a):
 with torch.autocast('cuda',dtype=torch.bfloat16):
  y=core(a)
  return y.reshape(-1,2,12,2,7,2,768).mean((1,3,5))
def prepare(x):
 mean=torch.tensor([.485,.456,.406],device='cuda');std=torch.tensor([.229,.224,.225],device='cuda')
 return ((torch.from_numpy(x).cuda().float()/255-mean)/std).permute(0,3,1,2).reshape(12,20,3,384,224).transpose(1,2).contiguous().bfloat16()
def bench():
 core,v,h=init()
 def save(i,x):
  np.save(P/f'bench{i}.npy',x[100])
  if i:return
  a=prepare(x)
  for n in [6,12]:
   torch.cuda.synchronize();start=time.time()
   for _ in range(3):
    core.zero_grad(set_to_none=True)
    z=dense(core,a[:n]);z.float().square().mean().backward()
    torch.cuda.synchronize()
    print('bench',n,z.shape,time.time()-start,torch.cuda.max_memory_allocated()/1e9,core.blocks[8].attn.qkv.weight.grad.norm().item(),flush=True)
    start=time.time()
   torch.cuda.empty_cache()
 cs=plan()
 print(render([cs['train'][2],cs['full'][0],cs['full02'][0],cs['full04'][0]],save))
if __name__=='__main__':bench()
