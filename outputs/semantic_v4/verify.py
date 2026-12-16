from rigs import *
import csv
O=H/'samples'
S=P/'samples'
def run():
    data=np.load(P/'labels.npz')
    meta=list(csv.DictReader((H/'manifest.csv').open(encoding='utf-8-sig')))
    rows=np.array([i for i,r in enumerate(meta) if r['split']!='quarantine'])
    a,b=int(data['train_end']),int(data['dev_end'])
    assert a==sum(r['split']=='train' for r in meta)
    assert np.array_equal(rows,data['source_rows'])
    assert np.array_equal(data['idx'],orig['idx'][rows])
    assert np.array_equal(rows[a:],np.arange(N,len(jobs))) and b-a==42
    assert np.array_equal(np.load(P/'all.npz')['labels'][rows],data['labels'])
    assert all((W/f'jepa/probe/vj{i}.npy').is_file() for i in data['idx'])
    assert not set(data['ids'][:a])&set(data['ids'][a:])
    info=json.loads((O/'index.json').read_text(encoding='utf8'))
    assert len(info)==10 and all(r['retained']==(r['row'] in rows[:a]) for r in info)
    with (O/'signals.csv').open('w',newline='',encoding='utf-8-sig') as file:
        w=csv.writer(file)
        keys=[13,7,2,15,3]
        w.writerow(['case','row','time_s','source_frame','shoulder_deg','pelvis_deg']+
                   [f'{v}_{data["names"][k]}' for v in ['old','new'] for k in keys])
        for k,r in enumerate(info):
            i=r['row']
            tr=np.load(S/f'{i}_trace.npz')
            assert np.array_equal(tr['gt'],orig['labels'][i])
            if r['retained']:assert np.array_equal(tr['q'],data['labels'][np.flatnonzero(rows==i)[0]])
            for t,phase in enumerate(tr['phase']):
                w.writerow([k+1,i,round(8*k+t/30,5),r['source_frame']+t,*np.degrees(phase),*tr['gt'][t,keys],*tr['q'][t,keys]])
    media={}
    for key,n in [('review',2400),('retained',1920)]:
        res=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v','-count_frames','-show_entries','stream=nb_read_frames,avg_frame_rate,duration,width,height','-of','json',str(O/f'{key}.mp4')]))['streams'][0]
        assert int(res['nb_read_frames'])==n and res['avg_frame_rate']=='30/1'
        media[key]=res
    output=dict(verified_rows=len(rows),train=a,dev=b-a,test=len(rows)-b,min_feature_cos=min(r['feature_cos'] for r in info),media=media)
    (H/'verification.json').write_text(json.dumps(output,indent=2))
    print(output)
if __name__=='__main__':run()
