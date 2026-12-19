"""Audit one full 128-phrase cycle of both 8 s data sources."""
import sys,json
import numpy as np
from primitive_bank import spec,replay,generate,stream,torch,cv2,Renderer,draw
from dance_bank import ROOT,retained
from collections import Counter

def audit(mode):
    rows=[]; ids=[];rejects=[];bodies=Counter()
    for i in range(len(retained(mode))//2):
        row=generate(2345,i,mode=mode,rejects=rejects)
        assert row['quality'][0]['ok'] and not row['quality'][0]['warnings']
        assert np.isfinite(row['motion']).all() and row['motion'].shape==(1,240,87)
        assert np.allclose(row['labels'][0]['beat'],np.arange(240)/15.)
        bodies[row['appearance']['body']]+=1
        ids.extend(row['plan']['cells'])
        rows.append(spec(row))
        if i%16==0:
            again=replay(json.loads(json.dumps(spec(row))))
            np.testing.assert_array_equal(row['motion'],again['motion'])
            shard=next(stream(2345,start=i-i%3,rank=i%3,workers=3,mode=mode))
            np.testing.assert_array_equal(shard['motion'],again['motion'])
    assert sorted(ids)==sorted(k for k,_ in retained(mode))
    assert len(set(ids))==len(ids)
    summary=dict(windows=len(rows),cells=len(set(ids)),bodies=bodies,recasts=sum(p['plan']['attempt'] for p in rows),
                 rejects=Counter(rejects))
    (ROOT/f'{mode}_scores.json').write_text(json.dumps(rows,allow_nan=False),'utf8')
    print(mode,summary,flush=True)
    return rows,summary

def review(rows):
    picks=np.random.default_rng(20261219).choice(len(rows),8,replace=False)
    ren=Renderer(indoor=True);sheets=[]
    try:
        for i in picks:
            row=replay(rows[i]);x=np.concatenate(list(draw(ren,row)))
            assert len(x)==240
            images=[]
            for frame in [16,44,75,99,136,164,195,219]:
                image=cv2.resize(x[frame],(110,189),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
                cv2.putText(image,str(row['plan']['cells'][frame//120]),(3,14),0,.41,(20,250,245),1,cv2.LINE_AA)
                images.append(image)
            sheets.append(np.hstack(images))
    finally:ren.close()
    cv2.imwrite(str(ROOT/'bank_review.jpg'),np.vstack(sheets))
    return picks.tolist()

def smoke(mode):
    from primitive_train_stream import support_stream
    ds=support_stream(mode=mode)
    try:
        spec,batch=next(ds)
        assert spec['plan']['source_bank']==mode
        assert batch['x'].shape==(1,30,84,768) and batch['beat'].shape==(1,240)
        assert all(np.isfinite(v).all() for v in batch.values())
        print('features',mode,spec['plan']['cells'],batch['x'].shape,flush=True)
    finally:ds.close()

if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    report={}
    for mode in ('coverage','uniform_bank'):
        rows,report[mode]=audit(mode)
        if mode=='coverage':report[mode]['review']=review(rows)
        if '--gpu' in sys.argv:smoke(mode)
    (ROOT/'bank_audit.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')
