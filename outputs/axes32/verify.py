from pathlib import Path
import numpy as np,json,zipfile,subprocess
H=Path(__file__).resolve().parent
def check(f,n):
 r=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,nb_frames,duration','-of','json',str(f)]))['streams']
 print(f.name,r,flush=True)
 a,b=r;assert a['codec_name']=='h264' and int(a['nb_frames'])==n and b['codec_name']=='aac' and abs(float(b['duration'])-n/30)<.08
 subprocess.run(['ffmpeg','-v','error','-xerror','-threads','4','-i',str(f),'-f','null','-'],check=True)
if __name__=='__main__':
 videos=sorted(H.glob('*_compare.mp4'));assert len(videos)==3
 cmd=['ffmpeg','-y','-loglevel','error']
 for f,start in zip(videos,[44,49.5,19]):
  cmd+=['-ss',str(start),'-t','12','-i',str(f)]
 fc=''.join(f'[{i}:v]setpts=PTS-STARTPTS[v{i}];[{i}:a]aresample=48000,asetpts=PTS-STARTPTS[a{i}];' for i in range(3))+'[v0][a0][v1][a1][v2][a2]concat=n=3:v=1:a=1[v][a]'
 out=H/'highlights.mp4'
 subprocess.run(cmd+['-filter_complex',fc,'-map','[v]','-map','[a]','-c:v','h264_nvenc','-preset','p4','-b:v','0','-cq','18','-pix_fmt','yuv420p','-r','30','-c:a','aac','-b:a','160k','-movflags','+faststart','-t','36',str(out)],check=True)
 check(out,1080)
 for f,n in zip(videos,[2700,2550,8880]):check(f,n)
