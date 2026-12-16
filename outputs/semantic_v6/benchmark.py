"""Evaluate the development-selected checkpoint once, keeping repeated views together."""
from train import ActionFirst, Head, SAVE, HERE, PROJECT, features, truth, physical, lab, D, L, REAL, HEADING, PAIRED
from focus_analysis import scores, ranked
import json, torch, numpy as np

def load_head(path,cls=ActionFirst):
    net=cls()
    data=torch.load(SAVE/path,weights_only=True,map_location='cpu')
    net.load_state_dict(data['head'] if 'head' in data else data,strict=True)
    return net.eval().cuda()

@torch.inference_mode()
def run():
    old=np.load(PROJECT/'cache/runs/temporal_v5/focus_C.npz')
    models={'no6':load_head('c40.pt',Head),'v6':load_head('v6.pt'),'final':load_head('action_final.pt')}
    best=load_head('action_best.pt')
    for k,v in best.state_dict().items():assert torch.equal(v,models['v6'].state_dict()[k])
    report={}
    for domain in ('synthetic','paired'):
        if domain=='paired':
            t,mask,ids,yaw=REAL[:,:,:32],PAIRED['valid'],PAIRED['seq'],HEADING
            x=features('C',None)
        else:
            t,ids=truth[D:L,:,:32],lab['ids'][D:L]
            mask=np.ones(t.shape[:2],bool)
            yaw=np.rad2deg(np.arctan2(physical[D:L,:,5],physical[D:L,:,6]))
            x=features('C',np.arange(D,L))
        pred={m:old[domain+'_'+m].astype(float) for m in ['joint','no6','pure']}
        heading={}
        for m,net in models.items():
            q,r=[torch.cat(items).cpu().numpy() for items in zip(*[net(b.cuda()) for b in x.split(16)])]
            if m=='no6':
                print(domain,'control max diff',np.max(abs(pred[m]-q)))
                np.testing.assert_allclose(q,pred[m],atol=.001,rtol=0)
            else:pred[m]=q.astype(float)
            angle=np.degrees(np.arctan2(r[...,0],r[...,1]))
            heading[m]=float(abs((angle-yaw+180)%360-180)[mask].mean())
        rows=dict(groups=len(np.unique(ids)),samples=len(ids),frames=int(mask.sum()),heading_mae=heading)
        draws={}
        for m,q in pred.items():
            v,corr,rows['classes']=scores(q,t,mask,ids)
            draws[m]=v
            rows[m]=dict(corr=corr,**{k:float(a[0]) for k,a in v.items()})
            ranking={}
            for i,name in enumerate(lab['names']):
                y=t[:,:,i][mask]
                if not (abs(y)>=.35).any():continue
                limit=int((abs(pred['no6'][:,:,i][mask])>=.35).sum())
                z=q[:,:,i][mask]
                ranking[str(name)]=dict(**ranked(z,y,limit),proposals=int((abs(z)>=.35).sum()))
            for metric in ('signed_ap','equal_budget_f1'):
                rows[m]['macro_'+metric]=float(np.mean([item[metric] for item in ranking.values()]))
            rows[m]['ranking']=ranking
            print(domain,m,'macro,hip,heading',rows[m]['macro'],rows[m].get('hip_twist'),heading.get(m))
        for ref in ('joint','no6','pure'):
            delta={}
            for k,a in draws['v6'].items():
                d=a-draws[ref][k]
                delta[k]=[float(d[0]),*np.nanpercentile(d[1:],[2.5,97.5]).tolist()]
            rows['v6-'+ref]=delta
        report[domain]=rows
        del x
    (HERE/'benchmark.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':run()
