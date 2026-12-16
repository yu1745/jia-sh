"""Run both heads on the same saved C40 inputs from five full-length videos."""
from run import HERE,LOG,PROJECT,sys,json
from compare_indoor import predict,baseline,model,torch,np,lab
sys.path.insert(0,str(HERE.parents[1]/'semantic_v6'))
from model import merge

@torch.inference_mode()
def main():
    report={}
    nets={'curtain':baseline().cuda().eval(),'indoor':model('final').cuda().eval()}
    for key in ('hip','first','second','occlusion','wide'):
        stored=LOG.parent/'semantic_v6'
        src=np.load(stored/(key+'.npz'))
        old=np.load(stored/(key+'_controls.npz'))
        assert list(old['names'])==list(lab['names'])==list(src['names'])
        x=torch.from_numpy(np.load(LOG.parent/'c40_scale'/(key+'.npy'),mmap_mode='c'))
        n=len(src['strength'])
        assert len(src['starts'])==len(x)
        report[key]={}
        data={}
        for name,net in nets.items():
            q=predict(net,x)
            raw=merge(q,np.zeros((*q.shape[:2],2)),src['starts'],n)[0]
            assert raw.shape==(n,32) and np.isfinite(raw).all()
            if name=='curtain':np.testing.assert_allclose(raw,old['pure'],atol=.001,rtol=0)
            data[name]=raw
            summary=report[key][name]={}
            for channel in ('hip_twist','hip_side','chest_twist','level'):
                u=abs(raw[:,list(lab['names']).index(channel)])
                r=summary[channel]=dict(mean=float(u.mean()),active_frames=int((u>=.35).sum()),frames=n)
                if key=='hip':r['regions']=[float(u[a:b].mean()) for a,b in [(90,330),(330,495),(570,810)]]
            print(key,name,summary['hip_twist'],flush=True)
        dst=LOG/(key+'_indoor.npz')
        tmp=dst.with_suffix('.partial.npz')
        np.savez(tmp,names=src['names'],**data)
        tmp.replace(dst)
    (HERE/'playback.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',newline='\n')

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
