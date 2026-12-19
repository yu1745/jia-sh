"""Build the native player after both sets of burned-in MP4s have finished."""
import json
from pathlib import Path
import subprocess
import numpy as np
from real_clips import KEYS

BASE=Path(__file__).resolve().parents[2]/'artifacts/action_query'
REAL=BASE/'roll_scale/real_dance'

def probe(path):
    packet=json.loads(subprocess.check_output([
        'ffprobe','-v','error','-show_entries',
        'stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration',
        '-of','json',str(path)]))
    return {s['codec_type']:s for s in packet['streams']}

def audio_hash(path):
    return subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),
        '-map','0:a:0','-c:a','copy','-f','hash','-hash','sha256','-']).strip()

def publish():
    peaks={}
    updated={'native_grid5':{},'native_focus':{}}
    for k in KEYS:
        file=k+'.mp4'
        original=BASE/('v3' if k=='portrait' else 'v2')/file
        ref=probe(original)
        audio=audio_hash(original)
        folders=[REAL,BASE/'knee/native_dance',BASE/'knee/native_roll8',BASE/'knee/native_grid5']
        if k=='black':folders.append(BASE/'knee/native_focus')
        for folder in folders:
            path=folder/file
            streams=probe(path)
            for name in ('video','audio'):
                a,b=ref[name],streams[name]
                for field in ('nb_frames','width','height','r_frame_rate'):
                    assert a.get(field)==b.get(field),(k,field,a,b)
                assert abs(float(a['duration'])-float(b['duration']))<.04,(path,a,b)
            assert audio==audio_hash(path),f'audio changed for {path}'
            assert streams['video']['codec_name']=='h264'
        num,den=map(int,ref['video']['r_frame_rate'].split('/'))
        time=np.arange(int(ref['video']['nb_frames']))*den/num
        arr=np.loadtxt(REAL/(k+'.csv'),skiprows=1,delimiter=',')
        change=abs(np.interp(time,arr[:,0],arr[:,3]-arr[:,1]))
        for mode,values in updated.items():
            if mode=='native_focus' and k!='black':continue
            label='black_portrait' if mode=='native_focus' else k
            a=np.loadtxt(BASE/'grid5/real'/(label+'.csv'),skiprows=1,delimiter=',')
            assert a.shape==(len(arr),12) and np.isfinite(a).all()
            assert np.max(abs(a[:,9]-arr[:,3]))<.001
            ref=arr[:,3] if mode=='native_focus' else a[:,9]
            delta=abs(np.interp(time,a[:,0],a[:,3]-ref))
            j=int(delta.argmax())
            values[k]=[float(time[j]),float(delta[j])]
        peak=int(change.argmax())
        peaks[k]=[float(time[peak]),float(change[peak])]
        print(k,len(time),'frames, identical audio, peak',peaks[k],flush=True)
    template=Path(__file__).with_name('native_review.html').read_text('utf-8')
    for k in KEYS:
        assert f'<option value="{k}">' in template,f'Video missing from the selector: {k}'
    assert template.count('/*PEAKS*/{}')==1
    page=template.replace('/*PEAKS*/{}',json.dumps(peaks,allow_nan=False))
    assert page.count('/*GRIDPEAKS*/{}')==1
    page=page.replace('/*GRIDPEAKS*/{}',json.dumps(updated,allow_nan=False))
    assert (BASE/'grid5/report.html').is_file()
    output=BASE/'knee/real_review.html'
    tmp=output.with_suffix('.partial.html')
    tmp.write_text(page,'utf-8')
    tmp.replace(output)

if __name__=='__main__':publish()
