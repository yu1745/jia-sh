"""Render new full-frame examples and cache exactly the V4 feature grid."""
import numpy as np,sys,json,time,inspect
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'semantic_v5'
sys.path[:0]=[str(H.parents[1]/'checkpoint'),str(H.parent/'pure')]
import reproduce,render8 as r,torch
back='--back' in sys.argv
sides='--sides' in sys.argv
paired='--paired' in sys.argv
if paired:
    ref=np.load(W/'semantic_v4/labels.npz')
    orig=json.loads((W/'semantic_proto/jobs.json').read_text())
    base=int(ref['dev_end'])
    cs=[]
    for i,idx in enumerate(ref['source_rows'][base:base+65]):
        c=orig[idx]
        assert c['bank']=='full' and ref['ids'][base+i]==c['id']
        cs.append(dict(c,wear=c.get('actual',c['wear']),seed=9800000+int(ref['idx'][base+i]),
                       index=i,theta=c['theta']+np.pi,offset=-c['offset']))
else:cs=json.loads((H/('sides.json' if sides else 'back.json' if back else 'recipes.json')).read_text())
def convert(buf):
    pixels=np.frombuffer(buf,np.uint8).reshape(4608,4320,4)[::-1,:,:3]
    x=pixels.reshape(12,384,20,216,3).transpose(0,2,1,3,4)
    return np.pad(x.reshape(240,384,216,3),((0,0),(0,0),(4,4),(0,0)),constant_values=127)
@torch.inference_mode()
def run():
    label='paired' if paired else 'sides' if sides else 'back' if back else 'extra'
    if not paired:assert np.array_equal([c['id'] for c in cs],np.load(P/f'{label}.npz')['ids'])
    if (P/f'{label}.npy').exists() and '--refresh' not in sys.argv:
        assert np.load(P/f'{label}.npy',mmap_mode='r').shape==(len(cs),60,84,768)
        print('cache hit',label,len(cs))
        return
    core=reproduce.core()
    home=P/'paired_test' if paired else P/'sides_view' if sides else P/'back_view' if back else P
    home.mkdir(exist_ok=True)
    env=dict(r.env,build=lambda mode:None,convert=convert,P=home)
    exec(inspect.getsource(r.stream.render).replace('1440*2560','4320*4608').replace('page.html','hi.html').replace('timeout=40','timeout=120'),env)
    cache=home/'cache';cache.mkdir(exist_ok=True)
    t=time.time()
    todo=[c for c in cs if '--refresh' in sys.argv or not (cache/f"{c['index']}.npy").exists()]
    def save(k,x):
        i=todo[k]['index']
        z=reproduce.features_rgb(core,x).cpu().numpy()[0]
        assert z.shape==(60,84,768) and np.isfinite(z).all() and z.std(dtype='f')>.1
        np.save(cache/f'{i}.tmp.npy',z);(cache/f'{i}.tmp.npy').replace(cache/f'{i}.npy')
        if i%20==0:print(k,i,time.time()-t)
        if i<4 and not paired and not sides:np.save(home/f'example{i}.npy',x)
    if todo:print(env['render'](todo,save,1))
    out=np.lib.format.open_memmap(P/f'{label}.tmp.npy',mode='w+',dtype='float16',shape=(len(cs),60,84,768))
    for k in range(len(cs)):out[k]=np.load(cache/f'{k}.npy')
    out.flush();del out
    (P/f'{label}.tmp.npy').replace(P/f'{label}.npy')
    print('ready',len(cs),time.time()-t)
if __name__=='__main__':run()
