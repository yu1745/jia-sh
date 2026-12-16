"""Replay actual training rows from their original high-resolution render recipes."""
import sys,inspect,hashlib
from network import *
from scorer import score
from collections import Counter
O=HERE/'samples'
S=P/'samples'
O.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
jobs=json.loads((W/'semantic_proto/jobs.json').read_text())
data=np.load(P/'labels.npz')
y=data['labels'][:N]
idx=data['idx'][:N]
def select():
    assert np.array_equal(idx,np.arange(237,2001)) and np.array_equal(data['names'],names)
    hip=y[:,:,13];ch=y[:,:,7];low=y[:,:,3];bounce=y[:,:,20]
    strong=abs(hip)>=.35
    both=strong&(low>=.35)
    standing=strong&(low<.15)
    used=set()
    rows=[]
    def add(title,values,mask):
        i=next(int(i) for i in np.argsort(-values,kind='stable') if jobs[i]['id'] not in used)
        used.add(jobs[i]['id'])
        rows.append((title,i,mask[i]))
    def balanced(mask):
        pos=(mask&(hip>0)).sum(1);neg=(mask&(hip<0)).sum(1)
        return np.minimum(pos,neg)+.1*(pos+neg)
    add('低位扭胯 · 双向',balanced(both),both)
    add('低位扭胯 · 正向', (both&(hip>0)).sum(1),both&(hip>0))
    add('低位扭胯 · 负向', (both&(hip<0)).sum(1),both&(hip<0))
    add('高位扭胯 · 双向',balanced(standing),standing)
    separate=standing&(abs(ch)<.15)
    add('高位扭胯 · 弱扭胸',separate.sum(1),separate)
    opposite=strong&(abs(ch)>=.35)&(hip*ch<0)
    add('胸胯反向标注',opposite.sum(1),opposite)
    chest=(abs(ch)>=.35)&(abs(hip)<.15)
    add('扭胸对照 · 弱扭胯',chest.sum(1),chest)
    pulse=(low>=.35)&(abs(bounce)>=.35)&(abs(hip)<.15)
    add('低位律动对照',pulse.sum(1),pulse)
    rng=np.random.default_rng(20261216)
    for k in range(2):add('随机训练窗口 '+str(k+1),rng.random(N),strong)
    return rows
def replay(rows):
    sys.path.insert(0,str(HERE.parent/'pure'))
    import render8 as r
    def convert(buf):
        pixels=np.frombuffer(buf,np.uint8).reshape(4608,4320,4)[::-1,:,:3]
        x=pixels.reshape(12,384,20,216,3).transpose(0,2,1,3,4)
        return np.pad(x.reshape(240,384,216,3),((0,0),(0,0),(4,4),(0,0)),constant_values=127)
    # Use the existing training renderer and the original high.py tile unpacking.
    env=dict(r.env,build=lambda mode:None,convert=convert,P=S)
    exec(inspect.getsource(r.stream.render).replace('1440*2560','4320*4608').replace('page.html','hi.html').replace('timeout=40','timeout=100'),env)
    recipes=[dict(jobs[i],seed=9800000+int(idx[i]),wear=jobs[i].get('actual',jobs[i]['wear'])) for _,i,_ in rows]
    print([(int(i),r['id'],r['wear'],r['seed']) for (_,i,_),r in zip(rows,recipes)])
    print(env['render'](recipes,lambda k,x:np.save(S/f'{rows[k][1]}.npy',x),1))
@torch.inference_mode()
def verify(rows):
    sys.path.insert(0,str(HERE.parents[1]/'checkpoint'))
    import reproduce
    enc=reproduce.core()
    model=restore()
    rng=np.random.default_rng(1303)
    order=np.concatenate([rng.permutation(N) for _ in range(2500*16//N+1)])[:2500*16]
    result=[]
    for title,i,mask in rows:
        c=jobs[i];k=c['id'];f=c['start']
        steps=np.flatnonzero(order==i)//16+1
        assert steps[0]<=1750 and data['ids'][i]==k
        rgb=np.load(S/f'{i}.npy')
        z=reproduce.features_rgb(enc,rgb)
        ref=read([idx[i]]).cuda()
        cs=F.cosine_similarity(z.float(),ref.float(),dim=-1)[0].mean(-1)
        q=actions(model(ref)[0])[0].cpu().numpy()
        a=max(0,f-90)
        j=np.memmap(W/f'sixh/motion/{k}.bin','f','r').reshape(-1,17,3)[a:f+330]*np.array([1.,1.,-1.])
        x,h,axes=score(j,theta=c['theta'])
        h=np.radians(h)
        target=np.column_stack([x,np.sin(h),np.cos(h),axes])[f-a:f-a+240].astype('f')
        assert np.array_equal(target,y[i])
        print(i,round(float(cs.mean()),7),round(float(cs.min()),6),float((z==ref).float().mean()),int(mask.sum()),flush=True)
        result.append(dict(title=title,row=i,vj=int(idx[i]),motion=k,start=f,person=c.get('actual',c['wear']),
            seed=9800000+int(idx[i]),recipe=c,times_to_best=int((steps<=1750).sum()),first_step=int(steps[0]),
            feature_cos=float(cs.mean()),min_time_cos=float(cs.min()),equal=float((z==ref).float().mean()),
            exact_labels=True,focus_frames=int(mask.sum()),rgb_sha256=hashlib.sha256(rgb).hexdigest()))
        np.savez(S/f'{i}_trace.npz',q=q,gt=y[i],mask=mask)
    (O/'index.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    assert min(v['feature_cos'] for v in result)>.995
if __name__=='__main__':
    rows=select()
    replay(rows)
    verify(rows)
