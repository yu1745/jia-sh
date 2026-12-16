from windows import *
sys.path.insert(0,str(O.parent/'checkpoint'))
import reproduce,torch
from torch.nn.functional import adaptive_avg_pool2d
@torch.inference_mode()
def encode(core,x):
    B=len(x)
    mean=torch.tensor([.485,.456,.406],device='cuda')
    std=torch.tensor([.229,.224,.225],device='cuda')
    a=((torch.from_numpy(x).cuda().float()/255-mean)/std).reshape(-1,20,112,112,3).permute(0,4,1,2,3).contiguous().bfloat16()
    idx=torch.arange(60,device='cuda').view(-1,10,3).transpose(1,2).reshape(-1)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=(core.patch_embed(a)+core.video_mod_embed).reshape(B,60,49,768)
        z=z.index_select(1,idx).reshape(B*6,490,768)
        for blk in core.blocks:z=blk(z,T=10,H_patches=7,W_patches=7,mode='video')[0]
        z=core.norms_block[-1](z).reshape(B,60,49,768).index_select(1,idx.argsort())
        z=adaptive_avg_pool2d(z.reshape(-1,7,7,768).permute(0,3,1,2),(3,3))
        return z.permute(0,2,3,1).reshape(B,60,9,768).half().cpu().numpy()
def main():
    core=reproduce.core();t=time.time()
    batch=5
    for name in real:
        raw=np.load(P/f'patch/{name}.npz')['rgb']
        starts=np.load(O/f'semantic_v4/real/{name}.npz')['starts']
        a=np.stack([raw[i//2:i//2+120] for i in starts])
        y=np.concatenate([encode(core,a[j:j+batch]) for j in range(0,len(a),batch)])
        print(name,y.shape,y.std(dtype='f'),time.time()-t)
        np.save(P/f'{name}.npy',y)
    out=np.lib.format.open_memmap(P/'features.npy',mode='w+',dtype='float16',shape=(len(rows),60,9,768))
    for j in range(0,len(rows),batch):
        group=rows[j:j+batch]
        paths=[P/f'patch/{i}.npz' for i in group]
        for f in paths:
            for _ in range(240):
                if f.exists() and f.stat().st_size>=4516000:break
                time.sleep(.5)
        out[j:j+len(group)]=encode(core,np.stack([np.load(f)['rgb'] for f in paths]))
        if j%100==0:print(j,time.time()-t)
    out.flush();np.save(P/'order.npy',rows)
    print('done',time.time()-t)
if __name__=='__main__':main()
