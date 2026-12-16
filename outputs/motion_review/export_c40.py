"""Add an offline sidecar. Original catalog and V2-V5 series remain untouched."""
from pathlib import Path
import json
import numpy as np
H=Path(__file__).resolve().parent
A=H/'assets'
SRC=H.parents[1]/'cache/runs/semantic_v6'
TARGET=A/'c40'
TRACKS=['V6 C40','C40 去六轴','C40 联合','C40 纯动作']
SCALED=SRC.parent/'c40_scale'
INDOOR=SRC.parent/'c40_pure_indoor01'
def export():
    enabled=all((SCALED/f'{key}_scaled.npz').exists() for key in ('hip','first','second','occlusion','wide'))
    indoor=all((INDOOR/f'{key}_indoor.npz').exists() for key in ('hip','first','second','occlusion','wide'))
    tracks=TRACKS+(['纯动作 M','纯动作 L'] if enabled else [])
    if indoor:tracks.append('室内纯动作')
    TARGET.mkdir(exist_ok=True)
    raw=(A/'catalog.js').read_text(encoding='utf8')
    base=json.loads(raw.removeprefix('window.catalog=').removesuffix(';window.signals={};'))
    names=[s['key'] for s in base['schema'][:32]]
    assert len(base['schema'])==39
    keys=[]
    for clip in base['clips']:
        key=clip['id']
        if key not in ('hip','first','second','occlusion','wide'):continue
        v=np.load(SRC/'v6'/f'{key}.npz')
        old=np.load(SRC/f'{key}.npz')
        other=np.load(SRC/f'{key}_controls.npz')
        assert v['names'].tolist()==old['names'].tolist()==other['names'].tolist()==names and int(v['fps'])==30
        assert np.array_equal(v['starts'],old['starts'])
        assert np.isfinite(v['heading']).all() and len(v['heading'])==clip['n']
        packed={}
        arrays=[v['strength'],old['strength'],other['joint'],other['pure']]
        if enabled:
            with np.load(SCALED/f'{key}_scaled.npz') as scaled:
                assert scaled['names'].tolist()==names
                np.testing.assert_allclose(scaled['S'],other['pure'],atol=.001,rtol=0)
                arrays.extend([scaled['M'],scaled['L']])
        if indoor:
            with np.load(INDOOR/f'{key}_indoor.npz') as run:
                assert run['names'].tolist()==names
                np.testing.assert_allclose(run['curtain'],other['pure'],atol=.001,rtol=0)
                arrays.append(run['indoor'])
        for i,q in enumerate(arrays):
            assert q.shape==(clip['n'],32) and np.isfinite(q).all()
            values=q.astype(float).round(5).tolist()
            if i<2:
                for row,h in zip(values,(v,old)[i]['heading']):row.extend([None]*7+[round(float(h),4)])
            packed[tracks[i]]=values
        js='window.c40.data['+json.dumps(key)+']='+json.dumps(packed,ensure_ascii=False,separators=(',',':'),allow_nan=False)+';'
        tmp=TARGET/(key+'.tmp')
        tmp.write_text(js,encoding='utf8')
        tmp.replace(TARGET/(key+'.js'))
        keys.append(key)
        print(key,clip['n'])
    assert len(keys)==5
    info=dict(keys=keys,tracks=tracks,data={})
    (TARGET/'catalog.js').write_text('window.c40='+json.dumps(info,ensure_ascii=False)+';',encoding='utf8')
if __name__=='__main__':export()
