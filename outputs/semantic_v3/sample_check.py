"""Verify video timelines and audit strong labels against raw pelvis motion."""
from sample_view import *
from scipy.ndimage import gaussian_filter1d,minimum_filter1d,maximum_filter1d
from collections import Counter
import csv
def verify(f,n):
    res=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v','-show_entries','stream=nb_read_frames,avg_frame_rate,duration,width,height','-of','json',str(f)]))['streams'][0]
    assert int(res['nb_read_frames'])==n and res['avg_frame_rate']=='30/1' and abs(float(res['duration'])-n/30)<.001
    return res
def run():
    jobs=json.loads((W/'semantic_proto/jobs.json').read_text())[:1764]
    y=np.load(S.parent/'labels.npz')['labels'][:1764]
    headings=[]
    for c in jobs:
        j=np.memmap(W/f"sixh/motion/{c['id']}.bin",'f','r').reshape(-1,17,3)[c['start']:c['start']+240]
        v=j[:,11]-j[:,12]
        headings.append(np.degrees(np.unwrap(np.arctan2(v[:,2],v[:,0]))))
    a=gaussian_filter1d(np.array(headings),1.2,axis=1)
    span=maximum_filter1d(a,15,axis=1,mode='nearest')-minimum_filter1d(a,15,axis=1,mode='nearest')
    strong=np.abs(y[:,:,13])>=.35
    def audit(m):
        return dict(frames=int(m.sum()),opposite_chest_sign=int(((y[:,:,7]*y[:,:,13]<0)&m).sum()),
            also_strong_chest=int((m&(abs(y[:,:,7])>=.35)).sum()),within_3deg_15f=int((span[m]<3).sum()),
            within_3deg_entire_clip=int(m[np.ptp(a,axis=1)<3].sum()))
    result=dict(bg=Counter(c['bg'] for c in jobs),bgseeds=len(set(c['bgseed'] for c in jobs)),
        strong_hip=audit(strong),low_and_strong_hip=audit(strong&(y[:,:,3]>=.35)),samples=[],media={})
    for src in ['review','clean']:
        result['media'][src]=verify(O/(src+'.mp4'),2400)
    for k,r in enumerate(rows):
        i=r['row'];trace=np.load(S/f'{i}_trace.npz')
        xy,phase=rig(r)
        deg=np.degrees(np.unwrap(phase,axis=0))
        result['samples'].append(dict(row=i,shoulder_span=float(np.ptp(deg[:,0])),hip_span=float(np.ptp(deg[:,1])),
            strong_hip=int(strong[i].sum()),slow_strong_hip=int(((span[i]<3)&strong[i]).sum())))
        if k in [1,3]:
            dest=O/f'case{k+1:02d}.mp4'
            subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss',str(8*k),'-i',str(O/'review.mp4'),'-frames:v','240','-c','copy','-movflags','+faststart',str(dest)],check=True)
            result['media'][dest.name]=verify(dest,240)
        if k==0:
            with np.load(S.parent/'labels.npz') as data:names=list(data['names'])
            handle=(O/'trace.csv').open('w',newline='',encoding='utf-8-sig')
            writer=csv.writer(handle)
            writer.writerow(['case','row','frame','concat_seconds','source_frame','shoulder_yaw_deg','hip_yaw_deg']+['label_'+n for n in names]+['model_'+n for n in names])
        for t,(gt,q) in enumerate(zip(trace['gt'],trace['q'])):
            writer.writerow([k+1,i,t,round(k*8+t/30,5),r['start']+t,*np.round(deg[t],5),*np.round(gt[:32],5),*np.round(q[:32],5)])
    handle.close()
    print(result['strong_hip'],result['low_and_strong_hip'],result['media'])
    (O/'audit.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
