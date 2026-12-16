from audit_metrics import events,write
from pathlib import Path
import numpy as np,subprocess,json,csv,zipfile
R=Path(__file__).resolve().parent/'orient/real_C'
sources=sorted(R.parents[2].glob('BV*.mp4'))
def info(p):
 return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type,codec_name,duration,width,height,nb_frames,r_frame_rate','-of','json',str(p)]))['streams']
def check(p,n):
 v,a=info(p)
 assert v['codec_name']=='h264' and a['codec_type']=='audio' and int(v['nb_frames'])==n and v['r_frame_rate']=='30/1'
 assert (v['width'],v['height'])==(1440,852) and abs(float(a['duration'])-n/30)<.08
def stats(src):
 name=src.stem
 x=np.load(R/(name+'.npz'));r=x['r'];n=len(r)
 data=np.loadtxt(R/(name+'.csv'),skiprows=1,delimiter=',')
 assert len(data)==n and np.isfinite(data).all() and np.max(np.abs(data[:,2:5]-x['angles']))<1e-5
 dr=np.rad2deg(np.arccos(np.clip(((r[:-1]*r[1:]).sum((1,2))-1)/2,-1,1)))
 p=np.c_[np.zeros((n,3)),r.reshape(n,9)]
 e=events(p)
 summary=dict(source=name,frames=n,windows=len(x['starts']),turns=[dict(start=round(t[0]/30,2),mid=round(t[1]/30,2),end=round(t[2]/30,2),yaw=round(t[4])) for t in e],peak_deg=float(dr.max()),peak_s=float((dr.argmax()+1)/30),over15=int((dr>15).sum()),over30=int((dr>30).sum()))
 print(name,n,'turns',len(e),'max',round(dr.max(),1),'time',round(summary['peak_s'],2),'over15',summary['over15'],'over30',summary['over30'],flush=True)
 if n<3000:print(summary['turns'])
 return summary
def render():
 paths=[R/(src.stem+'_C.mp4') for src in sources]
 for p,n in zip(paths,[2700,2550,8880]):check(p,n)
 cmd=['ffmpeg','-loglevel','error','-y']
 for p,t in zip(paths,[50,49.5,19]):
  cmd+=['-ss',str(t),'-t','12','-i',str(p)]
 filters=''.join(f'[{i}:v]trim=end_frame=360,setpts=PTS-STARTPTS[v{i}];[{i}:a]aresample=48000,atrim=duration=12,asetpts=PTS-STARTPTS,afade=in:st=0:d=0.07,afade=out:st=11.88:d=0.12[a{i}];' for i in range(3))+'[v0][a0][v1][a1][v2][a2]concat=n=3:v=1:a=1[v][a]'
 out=R/'C203_highlights.mp4'
 subprocess.run(cmd+['-filter_complex',filters,'-map','[v]','-map','[a]','-c:v','libx264','-threads','6','-preset','veryfast','-crf','17','-c:a','aac','-b:a','160k','-movflags','+faststart',str(out)],check=True)
 check(out,1080)
 with zipfile.ZipFile(R/'C203_angles.zip','w',zipfile.ZIP_DEFLATED) as z:
  for src in sources:
   p=R/(src.stem+'.csv');z.write(p,p.name)
  z.write(R/'events.json','events.json')
if __name__=='__main__':
 results=[stats(src) for src in sources if (R/(src.stem+'.npz')).exists()]
 if len(results)==3:
  (R/'events.json').write_text(json.dumps(results,indent=2))
  render()
