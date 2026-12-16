"""Import encode_clip for one 100-frame RGB clip. Camera axes in metres, torso centered."""
from train_motion import *
@torch.no_grad()
def encode_clip(rgb,weights='warm551.pt'):
    rgb=np.asarray(rgb)
    assert rgb.dtype==np.uint8 and rgb.ndim==4 and rgb.shape[0]==100 and rgb.shape[-1]==3
    assert abs(rgb.shape[2]/rgb.shape[1]-9/16)<.01
    state=torch.load(H/weights,map_location='cpu',weights_only=True)
    m=Motion(state['lift']);m.load_state_dict(state['state']);m.cuda().eval()
    teacher=load('joint','cuda').requires_grad_(False)
    a=torch.from_numpy(np.ascontiguousarray(rgb)).cuda().permute(0,3,1,2)
    a=F.pad(F.interpolate(a.float(),size=(192,108),mode='bilinear',align_corners=False),(2,2,0,0),value=127)
    x=a.permute(0,2,3,1).reshape(25,4,192,112,3).permute(0,2,3,1,4).reshape(1,25,192,112,12)
    p,z,_=m(x.round()/127.5-1,teacher)
    return z[0].cpu().numpy(),p[0].cpu().numpy()
if __name__=='__main__':
    z,j=encode_clip(frames(jobs[16])[:,:,:,::-1])
    print(z.shape,j.shape,np.isfinite(j).all())

