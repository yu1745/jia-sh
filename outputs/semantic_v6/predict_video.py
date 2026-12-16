"""RGB video -> 30 Hz, 32 signed actions and an auxiliary pelvis heading in degrees."""
from model import *
import subprocess, argparse, time

COMMON='scale=216:384:flags=area,pad=224:384:4:0:color=0x808080'
GENERAL='fps=30,scale=224:384:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=area,pad=224:384:(ow-iw)/2:(oh-ih)/2:color=0x808080'
VIDEOS={
    'hip':(PROJECT/'work/validation/hip_front_back/source.mp4',1020,r'select=not(mod(n\,2)),scale=224:378:flags=area,pad=224:384:0:3:color=0x808080'),
    'occlusion':(PROJECT/'outputs/BV1rRhGekE4N.mp4',8880,'crop=360:480:246:0,pad=360:640:0:0:color=0x808080,'+COMMON),
    'first':(PROJECT/'outputs/BV1FyHX6zEUN_0330-0500.mp4',2700,COMMON),
    'second':(PROJECT/'outputs/BV1FyHX6zEUN_0735-0900.mp4',2550,COMMON),
    'wide':(PROJECT/'work/dino_new30.mp4',3727,'crop=594:864:471:0,pad=594:1056:0:96:color=0x808080,'+COMMON)
}
def windows(stream):
    buf=np.empty((240,384,224,3),np.uint8)
    size=buf[0].nbytes
    total=0
    while True:
        step=72 if total else 240
        data=stream.read(step*size)
        if not data:
            if not total:raise ValueError('Empty video')
            break
        if len(data)%size:raise ValueError('Truncated raw RGB frame')
        got=len(data)//size
        new=np.frombuffer(data,'u1').reshape(got,384,224,3)
        if total:
            buf[:-got]=buf[got:]
            buf[-got:]=new
        else:
            buf[:got]=new
            if got<240:buf[got:]=buf[got-1]
        total+=got
        yield max(0,total-240),total,buf
        if got<step:break

def process(runtime,src,filters,expected,dest,*,capture=None):
    enc,head,names=runtime
    start=time.perf_counter()
    cmd=['ffmpeg','-nostdin','-v','error','-i',str(src),'-vf',filters,'-fps_mode','passthrough',
         '-pix_fmt','rgb24','-an','-f','rawvideo','-']
    starts=[];pending=[];rows=[]
    def flush():
        x=torch.from_numpy(np.stack(pending)).cuda()
        if capture is not None:capture.append(x.cpu())
        q,h=head(x)
        rows.append((q.cpu().numpy(),h.cpu().numpy()));pending.clear()
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
        for i,n,rgb in windows(p.stdout):
            pending.append(enc.run(rgb)[0])
            starts.append(i)
            if len(pending)==16:
                flush();print(dest.name,n,round(time.perf_counter()-start,1),flush=True)
        if p.wait()!=0:raise RuntimeError('ffmpeg failed')
    if pending:flush()
    if expected is not None and n!=expected:raise ValueError((n,expected))
    assert np.array_equal(starts,np.unique(np.r_[np.arange(0,n-239,72),max(0,n-240)]))
    q,h=[np.concatenate(a) for a in zip(*rows)]
    actions,angle=merge(q,h,starts,n)
    dest.parent.mkdir(parents=True,exist_ok=True)
    file=Path(str(dest)+'.npz')
    tmp=file.with_suffix('.partial.npz')
    np.savez(tmp,strength=actions,heading=angle,names=names,starts=starts,fps=30)
    tmp.replace(file)
    csv=Path(str(dest)+'.csv')
    temp=csv.with_suffix('.partial.csv')
    np.savetxt(temp,np.column_stack([np.arange(n)/30,actions,angle]),fmt='%.6f',
               header=','.join(['seconds',*names,'hip_heading_deg']),comments='',delimiter=',')
    temp.replace(csv)
    print('done',dest.name,n,len(starts),round(time.perf_counter()-start,2),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--review',action='store_true',help='Use project validation video sources and exact crops.')
    source.add_argument('--video',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--weights',type=Path,default=WEIGHTS.parent/'v6.pt')
    args=parser.parse_args()
    jobs=VIDEOS if args.review else {args.video.stem:(args.video,None,GENERAL)}
    if args.out is None:
        args.out=OUT/('v6' if args.review else 'custom')
    runtime=load(args.weights)
    for k,(src,n,filters) in jobs.items():
        process(runtime,src,filters,n,args.out/k)
if __name__=='__main__':
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):main()
