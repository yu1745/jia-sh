from teacher import *
from collections import Counter
sys.path.insert(0,str(OUT/'jepa'))
from features import plan
import time
def pack():
    d=plan()
    jobs=sum([d[k] for k in ['train','dev','full','full02','full04']],[])
    ids=np.array([c['id'] for c in jobs])
    idx=np.r_[237:2001,0:237]
    assert len(jobs)==len(idx)
    assert np.array_equal(ids[1806:].reshape(3,65),np.tile(ids[1806:1871],(3,1)))
    assert not set(ids[:1764])&set(ids[1764:])
    assert not set(ids[1764:1806])&set(ids[1806:])
    print('motions',len(set(ids[:1764])),len(set(ids[1764:1806])),len(set(ids[1806:])))
    print('appearances',Counter(c.get('actual',c['wear']) for c in jobs[:1764]),Counter(c['wear'] for c in jobs[1806:1871]))
    cfg=config()
    y=np.zeros((2001,240,21),'f')
    gt=np.load(WORK/'jepa/followup/targets.npy',mmap_mode='r')
    assert gt.shape==(2001,240,12)
    start=time.time()
    for i,c in enumerate(jobs[:1871]):
        k=c['id'];f=c['start']
        raw=np.memmap(WORK/f'sixh/motion/{k}.raw','f','r').reshape(-1,87)
        pos=raw[f:f+240,10:13].astype(float)*.105
        a=c['theta'];co,si=np.cos(a),np.sin(a)
        C=np.array([[co,0,si],[0,1,0],[-si,0,co]])
        assert np.allclose((pos-pos[0])@C.T,gt[i,:,:3],atol=2e-5)
        lo=max(0,f-90)
        j=np.memmap(WORK/f'sixh/motion/{k}.bin','f','r').reshape(-1,17,3)[lo:f+330]*np.array([1.,1.,-1.])
        r=score(j,cfg,theta=a)
        sl=slice(f-lo,f-lo+240)
        h=np.radians(r['heading'][sl])
        y[i]=np.column_stack([r['strength'][sl],np.sin(h),np.cos(h),r['axes'][sl]])
        if i%500==0:print(i,time.time()-start,flush=True)
    y[1871:]=np.tile(y[1806:1871],(2,1,1))
    assert np.isfinite(y).all()
    assert np.array_equal(gt[1871:],np.tile(gt[1806:1871],(2,1,1)))
    np.savez(TMP/'labels.npz',labels=y,ids=ids,idx=idx)
    (BASE/'seeds_v2.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    (TMP/'jobs.json').write_text(json.dumps(jobs))
    for ix in [slice(0,1764),slice(1764,1806),slice(1806,1871)]:
        print('coverage',np.round((abs(y[ix,:,:13])>.35).mean((0,1))*100,2))
    print('packed',time.time()-start)
if __name__=='__main__':pack()
