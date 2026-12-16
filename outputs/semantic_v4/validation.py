"""Register a real-world validation source, with no synthetic target or training row."""
from pathlib import Path
import numpy as np,sys,json,hashlib,subprocess,shutil
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
D=W/'validation/hip_front_back'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run(source):
    D.mkdir(parents=True,exist_ok=True)
    master=D/'source.mp4'
    if not master.exists():shutil.copy2(source,master)
    assert sha(master)==sha(source)
    def check(f,n):
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height,avg_frame_rate,duration','-of','json',str(f)]))['streams'][0]
        assert int(info['nb_read_frames'])==n and info['avg_frame_rate']=='60/1'
        return info
    result=dict(source=str(master.relative_to(W)),split='validation_only',sha256=sha(master),metadata=check(master,2040),
        fps=60,frame_bounds='zero based, end excluded',annotation='visual / approximate, no 3D ground truth',
        visibility='knees and feet not reliably visible',action='hip motion, frontal and rear views',
        intervals=[dict(label=k,frames=[a,b]) for k,a,b in [('setup',0,180),('front',180,1005),('transition',1005,1080),
            ('back',1080,1950),('return',1950,2040)]],windows=[])
    for name,start in [('front',180),('back',1140)]:
        end=start+480
        dest=D/f'{name}.mp4'
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(master),'-an','-vf',f'trim=start_frame={start}:end_frame={end},settb=1/60,setpts=N','-r','60','-fps_mode','cfr',
            '-c:v','libx264','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)
        result['windows'].append(dict(name=name,frames=[start,end],indices_30hz=[start,end,2],metadata=check(dest,480)))
    (D/'manifest.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else D/'source.mp4')
