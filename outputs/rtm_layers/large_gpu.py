"""On-device inference. Match the square ROI, extra 32 pixel bars and SimCC convention of extract.py."""
from large_engine import D,P,trt,logger,torch,np
from torch.nn import functional as F
import time
class Engine:
    def __init__(self,name):
        self.runtime=trt.Runtime(logger)
        self.net=self.runtime.deserialize_cuda_engine((D/(name+'.plan')).read_bytes())
        self.ctx=self.net.create_execution_context()
        self.out={}
        for i in range(self.net.num_io_tensors):
            k=self.net.get_tensor_name(i)
            shape=tuple(self.net.get_tensor_shape(k))
            assert self.net.get_tensor_dtype(k)==trt.float32,(k,shape)
            if self.net.get_tensor_mode(k)==trt.TensorIOMode.OUTPUT:
                self.out[k]=torch.empty(shape,device='cuda')
                self.ctx.set_tensor_address(k,self.out[k].data_ptr())
            else:self.input=k;self.shape=shape
    def __call__(self,a):
        assert tuple(a.shape)==self.shape and a.is_contiguous()
        self.ctx.set_tensor_address(self.input,a.data_ptr())
        assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self.out

class GPU:
    def __init__(self):
        self.y=Engine('yolox');self.r=Engine('rtm')
        self.idx=torch.arange(25,device='cuda')
        self.mean=torch.tensor([123.675,116.28,103.53],device='cuda')[None,:,None,None]
        self.std=torch.tensor([58.395,57.12,57.375],device='cuda')[None,:,None,None]
        a=torch.arange(224,device='cuda').float()/224-.5
        self.g1=torch.stack(torch.meshgrid(a,a,indexing='xy'),-1)[None]
        b=torch.arange(192,device='cuda').float()*(224/192)
        self.g2=((torch.stack(torch.meshgrid(b,b,indexing='xy'),-1)[None]+.5)/112-1).expand(25,-1,-1,-1)
    def __call__(self,inrgb):
        h,w=inrgb.shape[1:3]
        ratio=416/max(h,w);rh,rw=round(h*ratio),round(w*ratio)
        rgb=inrgb.permute(0,3,1,2).float()
        bgr=F.interpolate(rgb.flip(1),size=(rh,rw),mode='bilinear',align_corners=False).round()
        boxes=self.y(F.pad(bgr,(0,416-rw,0,416-rh),value=114).contiguous())
        score,which=boxes['person'].max(1)
        x,y,X,Y=boxes['1189'][self.idx,which].T
        crop=torch.stack([(x+X)/2,(y+Y)/2,1.29*torch.maximum(X-x,Y-y)],1)/ratio
        valid=score>.30
        first=torch.where(valid,self.idx,25).min()
        take=torch.where(valid,self.idx,0).cummax(0).values.maximum(first)
        crop=torch.where(first<25,crop[take.clamp_max(24)],crop.new_ones((25,3))*self.fallback)
        xy=self.g1*crop[:,None,None,2:]+crop[:,None,None,:2]
        grid=(xy*32).round()/32+.5
        grid=torch.stack([grid[:,:,:,0]*(2/w)-1,grid[:,:,:,1]*(2/h)-1],-1)
        roi=F.grid_sample(rgb,grid,padding_mode='border',align_corners=False).round()
        roi=F.grid_sample(roi,self.g2,padding_mode='border',align_corners=False).round()
        patch=(F.pad(roi,(0,0,32,32),mode='replicate')-self.mean)/self.std
        r=self.r(patch.contiguous())
        sx,ix=r['simcc_x'].max(2);sy,iy=r['simcc_y'].max(2)
        z=torch.stack([ix*(112/192),(iy-64)*(112/192),torch.minimum(sx,sy)],2)
        return z,crop,score,r['624']
    def prepare(self,h):
        self.fallback=torch.tensor([54,h*.5,max(108,h)],device='cuda')
    def run(self,im):
        self.prepare(im.shape[1])
        return self(torch.as_tensor(im,device='cuda'))

@torch.inference_mode()
def bench():
    g=GPU()
    stats=[];now=time.time()
    for i in range(60):
        im=np.load(P/f'frames/{i}.npy')
        z,box,s,v=g.run(im)
        if i==0:print('first',s.mean().item(),z[0,0],v.min(),v.max(),flush=True)
        with np.load(P/f'full/{i}.npz') as f:
            a=f['z'];b=f['crops']
            u=(z.cpu().numpy()[:,:,:2]-112)*box.cpu().numpy()[:,None,2:]/224+box.cpu().numpy()[:,None,:2]
            ref=(a[:,:,:2]-112)*b[:,None,2:]/224+b[:,None,:2]
            stats.append([np.linalg.norm(u-ref,axis=2).mean(),abs(s.cpu().numpy()-f['score']).mean(),F.cosine_similarity(v.flatten(1),torch.from_numpy(f['D']).cuda().float().flatten(1)).mean().item()])
    print('vs reference',np.mean(stats,0),'sec',time.time()-now,flush=True)
    t=torch.as_tensor(im,device='cuda')
    torch.cuda.synchronize();now=time.time()
    for _ in range(100):g(t)
    torch.cuda.synchronize();print('seconds per window',(time.time()-now)/100,flush=True)
if __name__=='__main__':bench()
