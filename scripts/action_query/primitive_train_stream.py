"""One consumer can sample forever without persisting an ever-growing video dataset."""
from primitive_bank import *
import itertools
SEED=374933
N=192

def examples(seed=SEED,start=0,rank=0,workers=1):
 return stream(seed,start=start,rank=rank,workers=workers,paired=True)

def input_stream(seed=SEED,start=0,rank=0,workers=1):
 e=encoder();ren=Selected(indoor=True)
 try:
  for row in examples(seed,start,rank,workers):
   i=row['plan']['index']
   r=rand(seed,i,'crop')
   bottom=int(r.integers(217,285)) if r.random()<.5 else 384
   yield spec(row),feature_pair(e,ren,row,bottom)
 finally:ren.close()

def support_stream(seed=SEED,start=0,rank=0,workers=1,mode='mixed',heldout=False):
 """Single 8 s samples with actual post-IK labels and support masks. No disk cache."""
 from primitive_contacts import JOINTS
 e=encoder();ren=Selected(indoor=True)
 try:
  for row in stream(seed,start=start,rank=rank,workers=workers,frames=240,
                    mode=mode,heldout=heldout):
   if row['plan']['version']==3 and row['quality'][0]['warnings']:continue
   rgb=np.concatenate(list(draw(ren,row)))
   pooled=encode(e,rgb[None])
   labels=row['labels'][0]
   support=np.stack([np.isfinite(row['contacts'][k][0,:,0]) for k in JOINTS],axis=-1)
   batch=dict(x=pooled,y=labels['roll'][None]/25,support=support[None],
              air=row['contacts']['air'],knee=labels['knee'][None],
              pelvis=labels['pelvis'][None])
   if 'beat' in labels:batch['beat']=labels['beat'][None]
   yield spec(row),batch
 finally:ren.close()

def review():
 ids=sorted(np.random.default_rng(8149).choice(N,10,replace=False).tolist())
 ren=Renderer(indoor=True);pics=[]
 try:
  for i in ids:
   row=next(examples(start=i))
   x=np.concatenate(list(draw(ren,row)))
   seq=[]
   for t in (12,49,89,121,150,191,225):
    a=cv2.resize(x[t],(109,187))[:,:,::-1].copy()
    cv2.putText(a,f"{i} {row['labels'][0]['roll'][t]:+.1f}",(2,15),0,.41,(20,255,255),1,cv2.LINE_AA)
    seq.append(a)
   pics.append(np.hstack(seq))
 finally:ren.close()
 cv2.imwrite(str(dest/'train_audit.jpg'),np.vstack(pics))
 print(ids,flush=True)

def build():
 dataset=input_stream();descs=[]
 try:
  for i,(description,batch) in enumerate(itertools.islice(dataset,N)):
   tmp=store/f'train{i}.tmp.npz'
   np.savez(tmp,**batch);tmp.replace(store/f'train{i}.npz')
   descs.append(description)
   if i%10==0:print(i,flush=True)
 finally:dataset.close()
 (dest/'train.json').write_text(json.dumps(descs,allow_nan=False))
if __name__=='__main__':
 import sys
 torch.set_num_threads(2);cv2.setNumThreads(1)
 if '--review' in sys.argv:review()
 else:build()
