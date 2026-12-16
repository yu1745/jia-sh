"""Cross the two C40 Pure checkpoints and both synthetic test sets. Fixed terminal step."""
from run import HERE,LOG,PROJECT,SAVE,sys,json
from fit_indoor import indoor_features,model,torch,np,N,D,L
from actions import features,location
from experiment import truth,lab,REAL,PAIRED,CACHE
from infer import combine
sys.path.insert(0,str(HERE.parents[1]/'semantic_v6/scale'))
from compare import aggregate
import hashlib

def baseline():
    net=model()
    path=location('C','pure')/'final.pt'
    version=json.loads((PROJECT/'versions/time-v5-c-pure.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==next(
        w['sha256'] for w in version['weights'] if w['file'].endswith('/final.pt'))
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return net

def predict(net,x):
    q=torch.cat([net(b.cuda()) for b in x.split(16)]).cpu().numpy()
    assert q.shape==(len(x),240,32) and np.isfinite(q).all()
    return q

def trace(path):
    out=[]
    for phase,steps in [('pre',2125),('final',1500)]:
        rows=json.loads((path/f'C_pure_{phase}.json').read_text())
        assert rows[-1]['step']==steps
        out.extend(dict(step=r['step']+(2125 if phase=='final' else 0),mse=r['loss'][1],dev=r['dev']) for r in rows)
    return out

@torch.inference_mode()
def main():
    old=np.load(CACHE/'focus_C.npz')
    models={'curtain':baseline().cuda().eval(),'indoor':model('final').cuda().eval()}
    result={'curves':{'curtain':trace(CACHE),'indoor':trace(LOG)}}
    arrays={}
    for domain in ('indoor_test','curtain_test','real'):
        if domain=='real':
            x=features('C')
            y,mask,ids=REAL[:,:,:32],PAIRED['valid'],PAIRED['seq']
        else:
            rows=np.arange(D,L)
            y=truth[rows,:,:32]
            mask=np.ones(y.shape[:2],bool)
            ids=lab['ids'][rows]
            x=indoor_features(rows) if domain=='indoor_test' else features('C',rows)
        stats=result[domain]=dict(groups=len(np.unique(ids)),frames=int(mask.sum()))
        draws={}
        for name,net in models.items():
            q=predict(net,x)
            if name=='curtain':
                base=q
                if domain!='indoor_test':
                    key='paired' if domain=='real' else 'synthetic'
                    np.testing.assert_allclose(q,old[key+'_pure'],atol=.001,rtol=0)
            arrays[domain+'_'+name]=q
            draws[name],summary=aggregate(q.astype(float),y,mask,ids,base,.35)
            summary.pop('calibrated')
            stats[name]=summary
            print(domain,name,'F1,MAE,AP,matched',*[round(summary[k],5) for k in ('macro','mae','signed_ap','equal_budget_f1')],flush=True)
        stats['paired_delta_95']={}
        for k,r in draws['indoor'].items():
            diff=r-draws['curtain'][k]
            stats['paired_delta_95'][k]=[float(diff[0]),*np.nanpercentile(diff[1:],[2.5,97.5]).tolist()]
        del x
    # This clip has no ground truth. These numbers only describe response magnitudes.
    hip=np.load(CACHE/'hip.npz')
    x=torch.from_numpy(hip['features'][:,2])
    result['hip_clip']={}
    for name,net in models.items():
        raw=combine(predict(net,x),1020,hip['starts'])
        arrays['hip_'+name]=raw
        result['hip_clip'][name]={key:[float(abs(raw[a:b,list(lab['names']).index(key)]).mean())
            for a,b in [(90,330),(330,495),(570,810)]] for key in ('hip_twist','hip_side','chest_twist','level')}
    np.savez(LOG/'outputs.npz',**arrays)
    (HERE/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',newline='\n')

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
