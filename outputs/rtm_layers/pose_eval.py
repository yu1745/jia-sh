from pose_train import *
from refined_eval import paired
from evaluate import angle,yaw,wrap
import csv
def save(name,rows):
    with (L/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
def run():
    ix=[i for i,c in enumerate(jobs) if c['role']=='test']
    y=np.load(P/'truth.npy')[ix,:,:12]
    ids=np.array([jobs[i]['id'] for i in ix]);gt=y[:,:,3:12].reshape(len(y),25,3,3)
    assert len(set(ids))==65 and len(y)==231
    rows=[];ci=[];seeds=[];dev=[]
    for arm in ['key','visual']:
        for m in MODELS:
            pref=[m+'_'+arm+str(s) for s in SEEDS]
            if not all((L/f'{k}.json').exists() for k in pref):continue
            val=[]
            for k in pref:
                j=json.loads((L/f'{k}.json').read_text())
                b=next(r for r in j['history'] if r['step']==j['step'])
                val.append(b)
            dev.append(dict(model=m,arm=arm,**{k:np.mean([b[k] for b in val]) for k in val[0] if k!='train'}))
            p=np.stack([np.load(L/f'{k}.npy') for k in pref])
            pred=ortho(torch.from_numpy(p[:,:,:,3:])).numpy()
            r=angle(pred,gt);dy=abs(wrap(yaw(pred)-yaw(gt)))
            e=abs(p[:,:,:,:3]-y[None,:,:,:3])*1000
            dz=(p[:,:,:,2]-y[None,:,:,2])
            dloss=5*(abs(dz).mean((1,2))+.65*abs(np.diff(dz,axis=2)).mean((1,2))+.55*abs(dz[:,:,4:]-dz[:,:,:-4]).mean((1,2)))
            aloss=np.array([angleloss(torch.from_numpy(a[:,:,3:]),torch.from_numpy(y)).item() for a in p])
            per=dict(score=aloss+.6*dloss,angle_loss=aloss,depth_loss=dloss,angle=r.mean((1,2)),yaw=dy.mean((1,2)),
                     over90=(dy>90).mean((1,2))*100,x=e[:,:,:,0].mean((1,2)),y=e[:,:,:,1].mean((1,2)),mm=e[:,:,:,2].mean((1,2)))
            for j,s in enumerate(SEEDS):seeds.append(dict(model=m,arm=arm,seed=s,**{k:v[j] for k,v in per.items()}))
            rows.append(dict(model=m,arm=arm,**{k:v.mean() for k,v in per.items()}))
            print(m,arm,np.round([rows[-1][k] for k in ('score','angle_loss','depth_loss','angle','yaw','mm')],4))
            diff=dict(angle=r.mean(0),yaw=dy.mean(0),mm=e[:,:,:,2].mean(0))
            if m=='rtm':ref=diff
            else:
                for k,v in diff.items():
                    ci.append(dict(model=m,arm=arm,metric=k,**paired((v-ref[k]).flatten(),np.repeat(ids,25))))
    if rows:
        save('dev',dev);save('test',rows);save('seeds',seeds);save('paired',ci)
        if len(dev)==len(MODELS)*2:
            best=min((r for r in dev if r['arm']=='visual'),key=lambda q:q['score'])
            (L/'selection.json').write_text(json.dumps(best,indent=2))
if __name__=='__main__':run()
