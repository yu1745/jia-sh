"""Additional offline playback tracks only. The standalone infer CLI has no training imports."""
import json
from predict_video import *
from actions import predict_actions
from dataset import lab

def main():
    report={}
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        runtime=load()
        assert runtime[2]==list(lab['names'])
        for key,(src,n,filters) in VIDEOS.items():
            dest=OUT/'recheck'/key
            x=[]
            process(runtime,src,filters,n,dest,capture=x)
            z=np.load(dest.with_suffix('.npz'))
            original=OUT/(key+'.npz')
            if not original.exists():raise RuntimeError('Generate C40 control tracks first')
            base=np.load(original)
            assert np.array_equal(base['starts'],z['starts'])
            diff=float(np.max(abs(base['strength']-z['strength'])))
            assert diff<.001,diff
            a=torch.cat(x);del x
            data={}
            for mode in ('joint','pure'):
                q=predict_actions('C',mode,a)
                data[mode]=merge(q,np.zeros((*q.shape[:2],2)),z['starts'],n)[0]
            del a
            assert np.isfinite(data['pure']).all() and np.isfinite(data['joint']).all()
            np.savez(OUT/f'{key}_controls.npz',names=runtime[2],**data)
            report[key]=dict(frames=n,windows=len(z['starts']),repeat_max=diff)
            print('controls',key,report[key],flush=True)
    (HERE/'validation.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
