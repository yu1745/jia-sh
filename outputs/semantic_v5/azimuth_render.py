"""Direct write to a single resumable FP16 file per split. No RGB cache."""
from extra_features import *
import hashlib,cv2
@torch.inference_mode()
def run():
    core=reproduce.core()
    home=P/'az_render';home.mkdir(exist_ok=True)
    env=dict(r.env,build=lambda mode:None,convert=convert,P=home)
    exec(inspect.getsource(r.stream.render).replace('1440*2560','4320*4608').replace('page.html','hi.html').replace('timeout=40','timeout=120'),env)
    for tag in ['azimuth','oblique']:
        recipes=(H/f'{tag}.json').read_bytes()
        cs=json.loads(recipes)
        assert np.array_equal(np.load(P/f'{tag}.npz')['ids'],[c['id'] for c in cs])
        dest=P/f'{tag}.npy';tmp=dest.with_suffix('.partial.npy')
        state=home/f'{tag}.json'
        key=hashlib.sha256(recipes).hexdigest()
        progress=json.loads(state.read_text()) if state.exists() else {'key':key,'done':[]}
        assert progress['key']==key
        if dest.exists():
            assert len(progress['done'])==len(cs)
            continue
        out=np.lib.format.open_memmap(tmp,mode='r+' if tmp.exists() else 'w+',dtype='float16',shape=(len(cs),60,84,768))
        todo=[c for c in cs if c['index'] not in progress['done']]
        t=time.time()
        def save(k,x):
            i=todo[k]['index'];z=reproduce.features_rgb(core,x).cpu().numpy()[0]
            assert z.shape==(60,84,768) and np.isfinite(z).all() and z.std(dtype='f')>.1
            out[i]=z
            progress['done'].append(i)
            if (k+1)%10==0 or k==len(todo)-1:
                out.flush()
                state.with_suffix('.tmp').write_text(json.dumps(progress))
                state.with_suffix('.tmp').replace(state)
                print(tag,k+1,round(time.time()-t,1))
            if i<8:
                cv2.imwrite(str(home/f'{tag}{i}.jpg'),cv2.resize(np.hstack(x[::60])[:,:,::-1],(448,192)))
        if todo:print(env['render'](todo,save,1))
        assert sorted(progress['done'])==list(range(len(cs)))
        out.flush();del out;tmp.replace(dest)
if __name__=='__main__':run()
