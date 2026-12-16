"""Evaluate square-trained models on exactly the same portrait RGB clips."""
from portrait_train import *
if __name__=='__main__':
    torch.set_num_threads(3);cv2.setNumThreads(1)
    x,u,p,r=lensdata('portrait',True)
    assert len(x)==32
    for group in ['far','near','paired']:
        for seed in [551,907,177]:
            m=RGB().cuda()
            m.load_state_dict(torch.load(H/f'{group}{seed}.pt',weights_only=True)['state'])
            m.grid=grid(24,14).cuda()
            z,a=infer(m,x)
            np.savez(H/f'{group}OnPortrait{seed}.npz',pred=z.cpu().numpy(),gt=p.cpu().numpy(),rot=matrix(a).cpu().numpy(),ref=r.cpu().numpy())
