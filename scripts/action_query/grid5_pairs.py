"""Paired pelvic studies based on fixed split-specific dance scores."""
from dance_batch_features import Selected,encoder,encode,draw,raster,torch,cv2
from grid5_data import *
from grid5_curves import FAMILIES
from dance_score import compile_plan,gate
from concurrent.futures import ThreadPoolExecutor
import argparse,copy

COUNTS={'train':192,'dev':32,'test':32}
def path(split,i):
    return STORE/'pairs'/split/f'{i:04d}.npz'

def sources(split):
    src=[j for j in read(OUT/'plan.json')['jobs'][split] if not j['bridge']]
    return np.random.default_rng(907119).permutation(src).tolist()

def generate(split,i,src):
    family=FAMILIES[i%len(FAMILIES)]
    # Disjoint attempt queues, one source score cannot seed two different pairs.
    for attempt,j in enumerate(src[i::COUNTS[split]]):
        d=read(location(j,'score'))
        cfg=d['appearance']
        rows=[]
        for sign in (1,-1):
            p=copy.deepcopy(d['plan'])
            for k,phr in enumerate(p['phrases']):
                phr['pelvic_study']=dict(kind=family,sign=sign,seed=851256+29*j['index']+k)
            row=compile_plan(p,cfg,False)
            q=row['quality'][0]
            if not q['ok'] or q['warnings'] or q['unassigned_frames']:break
            a=row['labels'][0]
            support=np.stack([np.isfinite(row['contacts'][k][0,:,0]) for k in gate.JOINTS],axis=-1)
            y=targets(cfg,row['motion'][0],dict(a,air=row['contacts']['air'][0],support=support))
            rows.append((row,y))
        if len(rows)!=2:continue
        y=np.stack([r[1] for r in rows])
        assert abs(y[0,:,0]+y[1,:,0]).max()<.01
        if family=='bow':assert abs(y[:,:,0]).max()<.001
        else:assert abs(y[:,:,0]).max()>8
        desc=dict(split=split,i=i,family=family,job=j,attempt=attempt,plans=[r[0]['plan'] for r in rows],
                  appearance=cfg,quality=[r[0]['quality'][0] for r in rows])
        return desc,[r[0] for r in rows],y
    raise RuntimeError(f'No valid paired choreography {split} {i}')

def render_pair(ren,item):
    d,rows,y=item
    rgb=np.stack([np.concatenate(list(draw(ren,row,bottom=d['job']['bottom']))) for row in rows])
    assert rgb.shape==(2,60,384,224,3) and np.mean(np.abs(rgb[0].astype('f')-rgb[1]))>.02
    return d,rgb,y

def pic(rgb,y,title):
    p=cv2.resize(rgb,(145,249),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    cv2.rectangle(p,(0,0),(144,29),(24,24,24),-1)
    pitch,yaw,roll,squat,arm,_=y
    for i,line in enumerate((f'{title} P{pitch:+.0f} Y{yaw:+.0f}',f'R{roll:+.0f} S{squat:.2f} A{arm:.2f}')):
        cv2.putText(p,line,(3,12+14*i),0,.365,(125,250,243),1,cv2.LINE_AA)
    return p

def qa(ren):
    rng=np.random.default_rng(65588)
    src=sources('train')
    pics=[];records=[]
    for i in [*range(6),*rng.integers(10,COUNTS['train'],size=2).tolist()]:
        d,rgb,y=render_pair(ren,generate('train',i,src))
        v=y[0,::4,5 if d['family']=='bow' else 0]
        ts=sorted([int(v.argmax()),int(v.argmin()),int(np.abs(v).argmin())])
        pics.append(np.hstack([pic(rgb[a,t],y[a,t*4],d['family']) for t in ts for a in range(2)]))
        records.append(dict(name=d['family'],id=i,source=d['job']['i'],frames=[4*t for t in ts]))
    cv2.imwrite(str(SAVE/'pairs.jpg'),np.vstack(pics))
    atomic(SAVE/'pilot.json',records)
    y=labels('train')
    pics=[]
    for i in [*rng.choice(len(y),4,replace=False),*rng.choice(np.where(y[:,:,3].max(1)>.8)[0],2,replace=False),
              *rng.choice(np.where(y[:,:,0].min(1)<-9)[0],2,replace=False)]:
        j=read(OUT/'plan.json')['jobs']['train'][i]
        rgb,meta=raster(ren,j)
        with np.load(location(j,'features')) as f:assert meta['rgb_hash']==str(f['rgb_hash'])
        pics.append(np.hstack([pic(rgb[t],y[i,t*4],str(i)) for t in (2,12,24,36,47,57)]))
    cv2.imwrite(str(SAVE/'dance.jpg'),np.vstack(pics))
    print('QA written',SAVE)

def commit(e,item):
    d,rgb,y=item
    x=encode(e,rgb)
    assert x.shape==(2,30,84,768) and x.dtype==np.float16
    f=path(d['split'],d['i'])
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix('.tmp.npz')
    np.savez(tmp,x=x,y=y,crop=d['job']['bottom']<384,body=d['job']['body'],source=d['job']['index'],
             signature=digest(d),family=d['family'])
    atomic(SAVE/'scores'/d['split']/(f.stem+'.json'),d)
    tmp.replace(f)

def build(ren):
    assert read(OUT/'encoder.json')['weight_sha256']==hashlib.sha256((ROOT/'work/jepa/model.safetensors').read_bytes()).hexdigest()
    e=encoder()
    start=time.monotonic()
    with ThreadPoolExecutor(1) as cpu,ThreadPoolExecutor(1) as gpu:
        last=None
        for split,n in COUNTS.items():
            src=sources(split)
            missing=[i for i in range(n) if not path(split,i).is_file()]
            if not missing:continue
            nxt=cpu.submit(generate,split,missing[0],src)
            for k,i in enumerate(missing):
                row=nxt.result()
                if k+1<len(missing):nxt=cpu.submit(generate,split,missing[k+1],src)
                item=render_pair(ren,row)
                if last:last.result()
                last=gpu.submit(commit,e,item)
                if (k+1)%8==0 or k==0:print(split,i+1,'/',n,'pairs dispatched',round(time.monotonic()-start,1),flush=True)
            last.result()
            print(split,'finished',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--qa',action='store_true')
    torch.set_num_threads(2);cv2.setNumThreads(1)
    ren=Selected(indoor=True)
    try:(qa if parser.parse_args().qa else build)(ren)
    finally:ren.close()
