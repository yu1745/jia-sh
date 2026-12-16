"""Keep frozen v2 features exactly aligned with the paired 3D windows."""
from motion import *
sys.path.insert(0,str(HERE.parents[1]/'checkpoint'))
import reproduce as v2
from semantic_net import read
@torch.inference_mode()
def extract(m,f):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        g=m.spatial[0]((f.float()-m.mean)*m.inv)
        h=m.spatial[1:](g)
        return torch.cat([h,g],-1).half().cpu().numpy()
@torch.inference_mode()
def synthetic():
    m=v2.restore()
    ix=np.load(W/'semantic_proto/labels.npz')['idx']
    blocks=[]
    for i in range(0,len(ix),16):
        blocks.append(extract(m,read(ix[i:i+16]).cuda()))
        if i%400==0:print(i,flush=True)
    np.save(P/'rgb.npy',np.concatenate(blocks))
@torch.inference_mode()
def real():
    m=v2.restore()
    enc=v2.core()
    files=sorted((P/'clips').glob('*.npy'))
    out=[];pred=[]
    for f in files:
        x=np.load(f)
        z=v2.features_rgb(enc,x)
        out.append(extract(m,z))
        pred.append(m(z)[0].float().cpu().numpy())
    assert len(out)==63
    np.savez(P/'paired_rgb.npz',rgb=np.concatenate(out),raw=np.concatenate(pred),keys=[f.stem for f in files])
if __name__=='__main__':
    if 'real' in sys.argv:real()
    else:synthetic()
