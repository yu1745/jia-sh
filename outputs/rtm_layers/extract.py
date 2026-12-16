"""Batch the original ONNX graphs in memory. Keep the highest-scoring person."""
from pathlib import Path
import sys,os,time,json
import numpy as np, cv2, torch, onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'rtm_layers'
sys.path.insert(0,str(W/'ort12'))
import onnxruntime as ort
N=25
cv2.setNumThreads(1)
def session(name):
    m=onnx.load(W/(name+'.onnx'));g=m.graph
    g.input[0].type.tensor_type.shape.dim[0].dim_value=N
    del g.value_info[:]
    if name=='yolox':
        for t in g.initializer:
            if t.name in ('493','508','1058','1082','1104'):
                a=nh.to_array(t).copy();a[0]=N;t.CopyFrom(nh.from_array(a,t.name))
        end=next(i for i,t in enumerate(g.node) if '1191' in t.output)
        del g.node[end+1:];del g.output[:]
        g.initializer.append(nh.from_array(np.array(0,dtype=np.int64),'person_idx'))
        g.node.append(h.make_node('Gather',['1191','person_idx'],['person'],axis=2))
        g.output.extend([h.make_tensor_value_info('1189',T.FLOAT,[N,None,4]),h.make_tensor_value_info('person',T.FLOAT,[N,None])])
    else:
        for q in g.output:q.type.tensor_type.shape.dim[0].dim_value=N
        g.output.extend([h.make_tensor_value_info('687',T.FLOAT,[N,17,256]),h.make_tensor_value_info('624',T.FLOAT,[N,768,8,6])])
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.log_severity_level=3
    s=ort.InferenceSession(m.SerializeToString(),opt,providers=[('CUDAExecutionProvider',{'cudnn_conv_algo_search':'HEURISTIC','use_tf32':'0'})])
    assert s.get_providers()[0]=='CUDAExecutionProvider'
    return s
class Extract:
    def __init__(self):
        ort.preload_dlls()
        self.det=session('yolox');self.rtm=session('rtm')
    def boxes(self,images):
        h,w=images.shape[1:3]
        inp=np.full((N,416,416,3),114,'u1')
        ratio=416/max(h,w);rh,rw=round(h*ratio),round(w*ratio)
        for i,im in enumerate(images):inp[i,:rh,:rw]=cv2.resize(im,(rw,rh))
        boxes,score=self.det.run(None,{'input':np.ascontiguousarray(inp.transpose(0,3,1,2),dtype=np.float32)})
        x,y,X,Y=boxes[np.arange(N),score.argmax(1)].T
        crops=np.stack([(x+X)/2,(y+Y)/2,1.29*np.maximum(X-x,Y-y)],1)/ratio
        score=score.max(1);good=np.flatnonzero(score>.30)
        if not len(good):crops[:]=[w/2,h/2,max(w,h)]
        else:
            for i in np.flatnonzero(score<=.30):crops[i]=crops[i-1 if i else good[0]]
        return crops,score
    def __call__(self,ims,crops=None):
        if crops is None:crops,score=self.boxes(ims)
        else:score=np.ones(N)
        patch=np.empty((N,256,192,3),'u1')
        for i,(img,(x,y,L)) in enumerate(zip(ims,crops)):
            mat=np.array([[L/224,0,x-L/2],[0,L/224,y-L/2]])
            a=cv2.warpAffine(img,mat,(224,224),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
            patch[i]=cv2.warpAffine(a,np.array([[192/224,0,0],[0,192/224,32]]),(192,256),borderMode=cv2.BORDER_REPLICATE)
        a=(patch[:,:,:,::-1].astype('f')-np.float32([123.675,116.28,103.53]))/np.float32([58.395,57.12,57.375])
        x,y,h,f=self.rtm.run(None,{'input':np.ascontiguousarray(a.transpose(0,3,1,2))})
        xy=(np.stack([x.argmax(2),y.argmax(2)],2)*.5-[0,32])*(224/192)
        z=np.concatenate([xy,np.minimum(x.max(2),y.max(2))[:,:,None]],2).astype('f')
        return dict(crops=crops,score=score,z=z,B=np.concatenate([x,y],2).astype('e'),C=h.astype('e'),D=f.astype('e'))
def write(path,arr):
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as dst:np.savez(dst,**arr)
    if path.exists():tmp.unlink()
    else:os.replace(tmp,path)
def main():
    ext=Extract()
    jobs=json.loads((H/'jobs.json').read_text())
    paths=[P/'full',P/'crop']
    for path in paths:path.mkdir(exist_ok=True)
    t=time.time();done=0
    for rnd in range(2):
        order=range(len(jobs)-1,-1,-1) if '--back' in sys.argv else range(len(jobs))
        for i in order:
            c=jobs[i]
            im=P/f'frames/{i}.npy'
            if not im.exists():continue
            for crop in [0,1]:
                if crop and c['role']=='train' and i%5!=0:continue
                dest=paths[crop]/f'{i}.npz'
                if dest.exists():continue
                frames=np.load(im)[:,:,:,::-1].copy()
                if crop:frames=frames[:,:(117,132,147)[(i//5)%3]]
                res=ext(frames)
                write(dest,res)
                done+=1
                if done in (1,5,20) or done%100==0:
                    print(done,i,round(time.time()-t,2),round(done*25/(time.time()-t),1),res['score'].mean(),flush=True)
                if '--smoke' in sys.argv and done>=5:return
    print('done',done,flush=True)
if __name__=='__main__':main()
