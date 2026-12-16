"""Local playback copies. Preserve every source frame and horizontal field of view."""
from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent
M=H/'assets/videos'
M.mkdir(exist_ok=True,parents=True)
for k,f,n in [('first','BV1FyHX6zEUN_0330-0500.mp4',2700),('second','BV1FyHX6zEUN_0735-0900.mp4',2550),
              ('wide','../work/dino_new30.mp4',3727),('occlusion','BV1rRhGekE4N.mp4',8880)]:
    dst=M/f'{k}-30fps.mp4'
    if not dst.exists() or not dst.stat().st_size:
        subprocess.run(['ffmpeg','-y','-hide_banner','-loglevel','error','-i',str(H.parent/f),'-an','-vf','settb=expr=1/30,setpts=N,scale=-2:min(ih\\,852)',
        '-fps_mode','cfr','-r','30','-c:v','libx264','-threads','4','-g','30','-crf','20','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)],check=True)
    count=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',str(dst)]))
    assert count==n,(count,n)
    print(k,n,flush=True)
