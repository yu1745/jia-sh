from assess import *
@torch.no_grad()
def main():
    torch.set_num_threads(3)
    x=torch.from_numpy(np.load(ROOT.parents[1]/'work/pretrain/v0.npy',mmap_mode='c')).to('cuda')
    _,p,r=labels(jobs)
    y=ev.normalize(p)
    rows=[]
    for mode in 'ABCD':
        for seed in [551,907,177]:
            path=ROOT/f'{mode}{seed}'
            state=torch.load(path.with_suffix('.pt'),weights_only=True,map_location='cpu')
            m=Model(mode).cuda()
            m.load_state_dict(state['state'])
            m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
            q,b=predict(m,x)
            with np.load(path.with_suffix('.npz')) as file:
                assert np.allclose(q[16:48].cpu().numpy(),file['p'][:32],atol=2e-4)
                assert np.allclose(b[16:48].cpu().numpy(),file['r'][:32],atol=2e-4)
            for part,s in [('train',slice(48,None)),('val',slice(0,16)),('test_original',slice(16,48))]:
                z=metrics(q[s],b[s],y[s],r[s]).mean(0)
                rows.append([mode,seed,part,len(x[s]),*z.tolist(),q[s,:,0].abs().mean().item(),y[s,:,0].abs().mean().item()])
        print(mode,np.round(np.array([row[4:] for row in rows[-9:]]).reshape(3,3,-1).mean(0)[:,[0,4,7,9,10]],4),flush=True)
    write('diagnostics','model seed split windows rot roll pitch yaw depth horizontal vertical xyz above45_pct depth_abs target_depth_abs',rows)
if __name__=='__main__':main()
