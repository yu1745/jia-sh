"""Single-person pose adapters with spatial features for YOLO11 and Intel OpenPose."""
from pose_inputs import *
import xml.etree.ElementTree as ET
import gc
class Intel:
    def __init__(self):
        d=B/'human-pose-estimation-0001'
        root=ET.parse(d.with_suffix('.xml'))
        data=d.with_suffix('.bin').read_bytes()
        edges={}
        for e in root.find('edges'):
            edges.setdefault(e.get('to-layer'),[]).append((int(e.get('to-port')),e.get('from-layer')))
        self.nodes=[];self.const={}
        def pair(s):return tuple(int(x) for x in s.split(','))
        for l in root.find('layers'):
            k=l.get('id');kind=l.get('type');name=l.get('name')
            attrs=l.find('data')
            args=[v for _,v in sorted(edges.get(k,[]))]
            if kind=='Const':
                assert attrs.get('element_type')=='f16'
                self.const[k]=torch.from_numpy(np.frombuffer(data,'<f2',int(attrs.get('size'))//2,int(attrs.get('offset'))).copy().reshape(pair(attrs.get('shape')))).cuda()
            elif kind=='Convert':self.const[k]=self.const[args[0]]
            elif kind=='Parameter':self.key=k
            else:
                meta={}
                if 'Convolution' in kind:
                    assert attrs.get('pads_begin')==attrs.get('pads_end')
                    meta=dict(stride=pair(attrs.get('strides')),padding=pair(attrs.get('pads_begin')),dilation=pair(attrs.get('dilations')))
                    w=self.const[args[1]]
                    if kind=='GroupConvolution':
                        meta['groups']=w.shape[0]
                        w=w.flatten(0,1)
                    self.const[args[1]]=w.contiguous(memory_format=torch.channels_last)
                self.nodes.append((k,kind,args,meta))
            if name=='Mrelu6_stage2_L2':self.feat=k
            if name=='Mconv7_stage2_L2':self.hm=k
        self.last={arg:k for k,_,args,_ in self.nodes for arg in args}
        self.order=torch.tensor([0,15,14,17,16,5,2,6,3,7,4,11,8,12,9,13,10],device='cuda')
    def __call__(self,a):
        store=dict(self.const);store[self.key]=a
        for k,kind,args,meta in self.nodes:
            z=store[args[0]]
            if kind=='Subtract':z=z-store[args[1]]
            elif kind=='Add':z=z+store[args[1]]
            elif kind=='ReLU':z=F.relu(z)
            elif kind=='Elu':z=F.elu(z)
            elif kind=='Concat':z=torch.cat([store[j] for j in args],1)
            elif 'Convolution' in kind:z=F.conv2d(z,store[args[1]],**meta)
            elif kind=='Result':continue
            else:raise ValueError(kind)
            store[k]=z
            for arg in args:
                if self.last[arg]==k and arg!=self.feat:store.pop(arg,None)
            if k==self.hm:break
        return store[self.hm].index_select(1,self.order),F.adaptive_avg_pool2d(store[self.feat][:,:,:,16:41],(8,6))
    def process(self,im,b):
        data=crop(im,b,256,456,192).flip(1)
        data[:,:,:,:100]=128;data[:,:,:,356:]=128
        return data.half().contiguous(memory_format=torch.channels_last)
    def points(self,y):
        x,v,score=refine(y)
        return torch.stack([(x*8+3.5-131.5)*(224/192),(v*8+3.5-31.5)*(224/192),score],2)

class Yolo:
    def __init__(self):
        from ultralytics import YOLO
        net=YOLO(str(B/'yolo11l-pose.pt')).model.eval().cuda()
        self.model=net.fuse(verbose=False).half()
        assert self.model.model[-1].kpt_shape==[17,3] or tuple(self.model.model[-1].kpt_shape)==(17,3)
        def feature(module,inputs):
            self.mid=inputs[0][1]
        self.model.model[-1].register_forward_pre_hook(feature)
    def __call__(self,a):
        y=self.model(a)[0]
        if isinstance(y,tuple):y=y[0]
        assert y.shape[1]==56
        return y,F.pad(F.adaptive_avg_pool2d(self.mid,(6,6)),(0,0,1,1))
    def process(self,im,b):return (crop(im,b,320,320,320)/255).half().contiguous()
    def points(self,y):
        best=y[:,4].argmax(1)
        z=y[torch.arange(len(y),device='cuda'),5:,best].reshape(len(y),17,3).float()
        z[:,:,:2]*=224/320
        return z

@torch.inference_mode()
def run(name):
    from pose_vit import Reduce
    start=time.time()
    m=Intel() if name=='intel' else Yolo()
    size=1
    _,im,b=next(batches(size=size));a=m.process(im,b)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):out=m(a)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):hm,v=m(a)
    red=Reduce(name);z=[]
    for i,im,b in batches(size=size):
        a.copy_(m.process(im,b));graph.replay()
        val=m.points(hm)
        z.append(val.cpu().numpy());red.add(i,v)
        if i%400==0:print(name,i,val[0,0].tolist(),round(time.time()-start,1),flush=True)
    save(name,z,red.saved,time.time()-start)

def rtm():
    from pose_vit import Reduce
    red=Reduce('rtm');now=time.time()
    for i in range(len(jobs)):
        with np.load(P/f'full/{i}.npz') as f:red.add(i,torch.as_tensor(f['D'],device='cuda'))
    np.save(B/'rtm_grid.npy',np.concatenate(red.saved).reshape(len(jobs),25,48,64))
    print('rtm',round(time.time()-now,1),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or ['intel','yolo','rtm']:
        if not (B/f'{name}_grid.npy').exists():
            if name=='rtm':rtm()
            else:run(name)
        gc.collect();torch.cuda.empty_cache()
