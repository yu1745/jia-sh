"""Evaluate all admitted rear frames. Select with validation only; bootstrap whole dances."""
from rear_data import *
from large_model import net
from evaluate import angle,yaw,wrap
from refined_eval import paired
import csv
def save(name,rows):
    with (L/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def restore(mode,s):
    if mode=='prior':return previous('hard',s)
    q=net('Q')
    q.load_state_dict(torch.load(L/f'{mode}{s}.pt',map_location='cpu',weights_only=True))
    return q.cuda().eval()
def choose():
    rows=[]
    for mode in ('rot','yaw'):
        for s in SEEDS:
            log=json.loads((L/f'{mode}{s}.json').read_text())
            b=log['history'][log['chosen']//500]
            rows.append(dict(mode=mode,seed=s,best=b['score'],angle=b['angle'],yaw=b['yaw'],bad=b['bad'],chosen=log['chosen'],stop=log['stop'],reason=log['reason']))
    save('runs',rows)
    mode=min(('rot','yaw'),key=lambda m:np.mean([r['best'] for r in rows if r['mode']==m]))
    candidate=min([r for r in rows if r['mode']==mode],key=lambda r:r['best'])
    (L/'selection.json').write_text(json.dumps(candidate,indent=2))
    print(candidate,flush=True)
    return candidate
def run():
    sel=choose()
    x,t,m,g,ids,v=data('test')
    mask=m.cpu().numpy();gt=t[:,:,3:].cpu().numpy().reshape(len(t),25,3,3)
    for role in ['train','dev']:
        priorids={q['id'] for q in json.loads((L/f'{role}_included.json').read_text())}
        assert set(ids).isdisjoint(priorids)
    groups={k:mask&(g[:,None]==k) for k in sorted(set(g))}
    groups.update(native_all=mask&np.isin(g[:,None],['natural','brief']),all=mask,
                  short=mask&(mask.sum(1,keepdims=True)<=3),edge=mask&(abs(yaw(gt))<150),middle=mask&(abs(yaw(gt))>=165))
    horizontal=np.linalg.norm(gt[...,::2,2],axis=-1)
    groups['near_vertical']=mask&(horizontal<.35)
    groups['regular_projection']=mask&(horizontal>=.35)
    rows=[];ci=[];details=[];errors={};diag=[]
    for mode in ('prior','rot','yaw','selected','ensemble'):
        if mode in ('prior','rot','yaw'):
            raw=torch.stack([predict(restore(mode,s),x,torch.arange(len(x),device='cuda')) for s in SEEDS])
            if mode==sel['mode']:bank=raw
        if mode=='selected':raw=bank[[SEEDS.index(sel['seed'])]]
        if mode=='ensemble':raw=bank.mean(0,keepdim=True)
        r=ortho(raw).cpu().numpy()
        y=abs(wrap(yaw(r)-yaw(gt)));a=angle(r,gt)
        bad=(y>90)*100.;hit=(abs(yaw(r))>=135)*100.
        errors[mode]=[u.mean(0) for u in (a,y,bad,hit)]
        ctx=v&~mask
        diag.append(dict(model=mode,context=int(ctx.sum()),context_rear=hit[:,ctx].mean(),front_rear=hit[:,ctx&(abs(yaw(gt))<45)].mean()))
        for group,q in groups.items():
            who=np.broadcast_to(ids[:,None],q.shape)[q]
            rows.append(dict(group=group,model=mode,windows=int(q.any(1).sum()),frames=int(q.sum()),dances=len(set(who)),
                             angle=a[:,q].mean(),yaw=y[:,q].mean(),over90=bad[:,q].mean(),recall=hit[:,q].mean(),p90=np.percentile(y[:,q],90)))
            if mode==sel['mode']:
                for metric,z,b in zip(['angle','yaw','over90','recall'],errors[mode],errors['prior']):
                    ci.append(dict(group=group,metric=metric,**paired((z-b)[q],who)))
            if mode in ('prior',sel['mode']) and group in ('original','hard','native_all','rotated','all','short'):
                print(group,mode,q.sum(),np.round([a[:,q].mean(),y[:,q].mean(),bad[:,q].mean(),hit[:,q].mean()],3))
    for k in np.unique(ids):
        q=mask&(ids[:,None]==k)
        details.append(dict(id=int(k),frames=int(q.sum()),prior=errors['prior'][1][q].mean(),candidate=errors[sel['mode']][1][q].mean(),
                            prior_bad=errors['prior'][2][q].mean(),candidate_bad=errors[sel['mode']][2][q].mean()))
    save('test',rows);save('paired',ci);save('by_dance',details);save('context_check',diag)
if __name__=='__main__':run()
