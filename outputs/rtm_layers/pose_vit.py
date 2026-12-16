from pose_inputs import *
import importlib.metadata as md,gc
ver=md.version
def validversion(key):
    v=ver(key)
    if v is None and key=='torch':return torch.__version__
    return v
md.version=validversion
from transformers import VitPoseForPoseEstimation
md.version=ver
models={'vb':'base-simple','pb':'plus-base','pl':'plus-large'}

class Reduce:
    def __init__(self,name):
        self.name=name;self.temp=[];self.saved=[];self.mat=None
    def add(self,start,data):
        data=data.permute(0,2,3,1).reshape(-1,48,data.shape[1]).half()
        if self.mat is None:
            self.temp.append(data)
            if start+len(data)//25<48:return
            allx=torch.cat(self.temp)
            flags=torch.tensor([c['role']=='train' for c in jobs[:len(allx)//25]],device='cuda').repeat_interleave(25)
            x=allx[flags].flatten(0,1).float()
            self.mean=x.mean(0);x=x-self.mean
            self.mat=torch.linalg.eigh(x.T@x/len(x))[1][:,-64:].contiguous()
            np.savez(B/f'{self.name}_pca.npz',mean=self.mean.cpu().numpy(),mat=self.mat.cpu().numpy())
            data=allx;self.temp=[]
        self.saved.append(((data.float()-self.mean)@self.mat).half().cpu().numpy())

def load(name):
    d=Path.home()/'.cache/huggingface/hub'/('models--usyd-community--vitpose-'+models[name])
    p=d/'snapshots'/(d/'refs/main').read_text().strip()
    model=VitPoseForPoseEstimation.from_pretrained(str(p),local_files_only=True,use_safetensors=True).eval()
    # Dataset index 0 is COCO. No other experts contribute for this batch.
    for layer in model.backbone.encoder.layer:
        if hasattr(layer.mlp,'experts'):layer.mlp.num_experts=1
    print(name,p.name,model.backbone.config._attn_implementation,flush=True)
    return model.cuda().half()
@torch.inference_mode()
def run(name):
    start=time.time()
    m=load(name)
    size=2 if name=='pl' else 4
    idx=torch.zeros(size*25,device='cuda',dtype=torch.long)
    mu=torch.tensor([123.675,116.28,103.53],device='cuda')[None,:,None,None]
    sd=torch.tensor([58.395,57.12,57.375],device='cuda')[None,:,None,None]
    def forward(a):
        state=m.backbone(a,dataset_index=idx[:len(a)]).feature_maps[-1]
        feat=state.transpose(1,2).reshape(len(a),-1,16,12).contiguous()
        return m.head(feat),F.avg_pool2d(feat,2)
    a=torch.zeros(size*25,3,256,192,device='cuda',dtype=torch.float16)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):out=forward(a)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):hm,v=forward(a)
    red=Reduce(name);z=[]
    for i,im,b in batches(size=size):
        inp=((crop(im,b,256,192,191)-mu)/sd).half()
        a[:len(inp)].copy_(inp);graph.replay()
        px,py,conf=refine(hm[:len(inp)])
        val=torch.stack([px*(224/47),(py*(255/63)-32)*(224/191),conf],2)
        z.append(val.cpu().numpy())
        red.add(i,v[:len(inp)])
        if i%400==0:print(name,i,val[0,0].tolist(),round(time.time()-start,1),flush=True)
    save(name,z,red.saved,time.time()-start)
if __name__=='__main__':
    for name in sys.argv[1:] or models:
        if not (B/f'{name}_grid.npy').exists():run(name)
        gc.collect();torch.cuda.empty_cache()
