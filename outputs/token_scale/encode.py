"""Single 100-frame 30 Hz portrait clip to standalone continuous motion tokens."""
from train import *
import argparse,cv2
@torch.no_grad()
def encode(rgb,weights):
    assert rgb.dtype==np.uint8 and len(rgb)==100 and rgb.shape[-1]==3
    if abs(rgb.shape[2]/rgb.shape[1]-9/16)>.02:
        raise ValueError('Expected portrait 9:16 frames')
    a=torch.from_numpy(np.ascontiguousarray(rgb)).cuda().permute(0,3,1,2)
    a=F.pad(F.interpolate(a.float(),size=(192,108),mode='bilinear',align_corners=False),(2,2,0,0),value=127)
    x=a.permute(0,2,3,1).reshape(25,4,192,112,3).permute(0,2,3,1,4).reshape(1,25,192,112,12).round()
    ck=torch.load(weights,map_location='cpu',weights_only=True)
    m=TokenVideo(ck['state']['time'].size(-1)==512).cuda().eval()
    m.load_state_dict(ck['state'])
    m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
    z,v,_=m(x/127.5-1)
    return dict(pose=z[0].cpu().numpy(),velocity=v[0].cpu().numpy(),origin=np.zeros(3,'f'),frames=np.array(100))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('video',help='9:16 video or demo for a held-out synthetic window')
    parser.add_argument('output')
    parser.add_argument('--weights',type=Path,default=H/'large.pt')
    parser.add_argument('--start',type=float,default=0.)
    args=parser.parse_args()
    if args.video=='demo':
        im=cv2.imread(str(W/'portrait_gpu'/f"{jobs[16]['seed']}.png"))
        rgb=im.reshape(10,256,10,144,3).transpose(0,2,1,3,4).reshape(100,256,144,3)[:,:,:,::-1]
    else:
        cap=cv2.VideoCapture(args.video)
        fps=cap.get(cv2.CAP_PROP_FPS)
        if fps<=0 or args.start<0:raise ValueError('Check video and start time')
        ids=np.rint((args.start+np.arange(100)/30)*fps).astype(int)
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(ids[0]))
        frames=[];n=ids[0]-1
        for i in ids:
            while n<i:
                ok,im=cap.read()
                if not ok:raise ValueError('Need 100 frames at 30 Hz')
                n+=1
            frames.append(cv2.resize(im,(144,256),interpolation=cv2.INTER_AREA)[:,:,::-1] if abs(im.shape[1]/im.shape[0]-9/16)<.02 else None)
        cap.release()
        if any(f is None for f in frames):raise ValueError('Expected 9:16 video')
        rgb=np.stack(frames)
    tokens=encode(rgb,args.weights)
    from codec import reconstruct
    check=reconstruct(load(),tokens)
    assert check.shape==(100,17,3) and check.isfinite().all()
    np.savez_compressed(args.output,**tokens)
    print(check.shape,tokens['pose'].shape,tokens['velocity'].shape)
