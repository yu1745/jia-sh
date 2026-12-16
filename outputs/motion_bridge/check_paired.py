"""Make a 40 s sampler and verify full decode, audio and CSV alignment."""
from pathlib import Path
import json,subprocess
import numpy as np
O=Path(__file__).resolve().parent/'six_compare'
spans=[('first',0,2700),('second',50,2550),('occlusion',257,8880),('wide',42,3727)]
def verify(name,n):
    f=O/(name+'.mp4')
    args=['ffprobe','-v','error','-threads','4','-count_frames','-show_entries','stream=codec_name,codec_type,width,height,avg_frame_rate,nb_read_frames,duration,start_time','-of','json',str(f)]
    data=json.loads(subprocess.check_output(args))
    v,a=data['streams']
    assert v['codec_name']=='h264' and a['codec_name']=='aac'
    assert int(v['nb_read_frames'])==n and v['avg_frame_rate']=='30/1' and (v['width'],v['height'])==(1600,900)
    assert abs(float(a['duration'])-n/30)<.08 and abs(float(a['start_time']))<.03
    if name!='highlights':
        x=np.loadtxt(O/(name+'.csv'),skiprows=1,delimiter=',')
        assert x.shape==(n,14) and np.isfinite(x).all()
        assert np.array_equal(x[:,0],np.arange(n))
        y=np.load(O/(name+'.npz'))['axes']
        z=np.load(O.parents[1]/f'semantic_proto/real/{name}.npz')['axes']
        assert np.max(abs(x[:,2:]-np.c_[z,y]))<1e-6
    print(name,n,a['duration'],flush=True)
    return data['streams']
def quick():
    out=O/'highlights.mp4'
    tmp=O/'sampler.tmp.mp4'
    cmd=['ffmpeg','-nostdin','-v','error']
    filters=[];labels=''
    for i,(name,start,n) in enumerate(spans):
        cmd+=['-ss',str(start),'-t','10','-i',str(O/f'{name}.mp4')]
        filters.extend([f'[{i}:v]trim=end_frame=300,setpts=PTS-STARTPTS[v{i}]',
            f'[{i}:a]aresample=48000,apad,atrim=duration=10,asetpts=PTS-STARTPTS,afade=in:st=0:d=0.1,afade=out:st=9.9:d=0.1[a{i}]'])
        labels+=f'[v{i}][a{i}]'
    filters.append(labels+'concat=n=4:v=1:a=1[v][a]')
    cmd+=['-filter_complex',';'.join(filters),'-map','[v]','-map','[a]','-fps_mode','cfr','-r','30','-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','18','-b:v','0','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart',str(tmp)]
    subprocess.run(cmd,check=True)
    tmp.replace(out)
if __name__=='__main__':
    quick()
    results={k:verify(k,n) for k,start,n in spans+[('highlights',0,1200)]}
    (O/'verification.json').write_text(json.dumps(results,indent=2))
