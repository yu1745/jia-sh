"""Audit the standalone output against the five aligned sources and the research readout."""
import json
from pathlib import Path
import numpy as np
from predict_video import VIDEOS,OUT,HERE
def verify():
    expect=json.loads((HERE/'export.json').read_text())
    reference=json.loads((HERE.parent/'temporal_v5/motion/comparison.json').read_text())['hip_response']['C']
    report={}
    for key,(_,n,_) in VIDEOS.items():
        def read(folder):
            data=np.load(folder/f'{key}.npz')
            v=np.loadtxt(folder/f'{key}.csv',skiprows=1,delimiter=',')
            assert v.shape==(n,34) and np.isfinite(v).all()
            assert data['names'].tolist()==expect['names']
            assert np.array_equal(data['starts'],np.load(HERE.parent/f'semantic_v4/real/{key}.npz')['starts'])
            np.testing.assert_allclose(v[:,0],np.arange(n)/30,rtol=0,atol=1e-6)
            np.testing.assert_allclose(v[:,1:33],data['strength'],rtol=0,atol=1e-6)
            np.testing.assert_allclose(v[:,-1],data['heading'],rtol=0,atol=1e-6)
            assert np.max(abs(v[:,1:33]))<=1.000001 and np.max(abs(v[:,-1]))<=180
            return data,v
        data,v=read(OUT)
        _,current=read(OUT/'v6')
        hip=v[:,14]
        report[key]=dict(frames=n,windows=len(data['starts']),hip_mean_abs=float(abs(hip).mean()),hip_active=float((abs(hip)>=.35).mean()))
        for tag,z in [('old',hip),('v6',current[:,14])]:
            report[key][tag]=dict(peak=float(abs(z).max()),mean=float(abs(z).mean()),active_frames=int((abs(z)>=.35).sum()))
            if key=='hip':
                report[key][tag]['regions']=[float(abs(z[a:b]).mean()) for a,b in [(90,330),(330,495),(570,810)]]
        if key=='hip':
            other=np.load(OUT/'hip_controls.npz')
            for tag,strength in [('joint',other['joint']),('pure',other['pure']),('no6',data['strength'])]:
                for action,values in reference[tag].items():
                    z=strength[:,expect['names'].index(action)]
                    actual=[float(abs(z[a:b]).mean()) for a,b in [(90,330),(330,495),(570,810)]]
                    np.testing.assert_allclose(values,actual,atol=.0002,rtol=0)
                    if action=='hip_twist':report[key][tag]=actual
        print(key,report[key])
    (HERE/'signals.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':verify()
