"""Evaluate the frozen checkpoint on old and newly rendered, motion-disjoint test views."""
from hard_train import B,harddata,prior,read_weights,SEEDS,angleloss,rot_error,predict,torch,np,P,H,L,json
from large_model import net,ortho
from evaluate import angle,yaw,wrap,diff
from refined_eval import paired
import csv
def save(name,rows):
    with (L/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def restore(m,s):
    if m=='prior':return read_weights('Qlong',s)
    q=net('Q')
    q.load_state_dict(torch.load(L/f'{m}{s}.pt',map_location='cpu',weights_only=True))
    return q.cuda().eval()
def evalset(label,x,t,ids,allmask,squat,rows,ci):
    idx=torch.arange(len(x),device='cuda')
    gt=t[:,:,3:12].reshape(len(t),25,3,3);gy=abs(yaw(gt))
    lean=t[:,:,12]
    groups={'full':allmask,'side':allmask&(gy>=60)&(gy<=120),'bend':allmask&(lean>=30)&(lean<=110),
            'deepbend':allmask&(lean>=50)&(lean<=110),'front':allmask&(gy<45)&(abs(lean)<20),'back':allmask&(gy>=135)}
    groups['bend_side']=groups['side']&groups['bend']
    if squat is None:groups['crop']=~allmask
    else:
        groups.update(squat=squat,squat_side=squat&groups['side'],squat_bend=squat&groups['bend'])
        plan=json.loads((L/'plan.json').read_text())
        deep=np.load(B/'deep_squat.npy')[[c['role']=='test' and (B/f'rgb/{i}.npy').exists() for i,c in enumerate(plan)]]
        assert deep.shape==squat.shape and not (deep&~squat).any()
        groups['deep_squat']=deep
    ref={}
    for m in ['prior','base','hard','average','selected']:
        if m in ('prior','base','hard'):
            raw=torch.stack([predict(restore(m,s),x,idx) for s in SEEDS])
        if m=='hard':bank=raw
        if m=='average':raw=bank.mean(0,keepdim=True)
        if m=='selected':
            seed=json.loads((L/'selection.json').read_text())['seed']
            raw=bank[[SEEDS.index(seed)]]
        rot=ortho(raw).cpu().numpy()
        err=angle(rot,gt);yerr=abs(wrap(yaw(rot)-yaw(gt)))
        d=angle(rot[:,:,1:]@rot[:,:,:-1].swapaxes(-1,-2),diff(gt))
        loss=np.mean([angleloss(p,torch.from_numpy(t).cuda()).item() for p in raw])
        if m in ('prior','base'):ref[m]=err.mean(0)
        for g,mask in groups.items():
            good=mask[:,1:]&mask[:,:-1]
            which=np.broadcast_to(ids[:,None],mask.shape)[mask]
            rows.append(dict(dataset=label,group=g,model=m,frames=int(mask.sum()),dances=len(set(which)),
                            angle=err[:,mask].mean(),yaw=yerr[:,mask].mean(),over90=(yerr[:,mask]>90).mean()*100,
                            step=d[:,good].mean(),whole_set_loss=loss if g=='full' else ''))
            if m=='hard':
                for key,val in ref.items():
                    ci.append(dict(dataset=label,group=g,reference=key,**paired((err.mean(0)-val)[mask],which)))
def run():
    logs=[];rows=[];ci=[]
    for m in ['base','hard']:
        for s in SEEDS:
            log=json.loads((L/f'{m}{s}.json').read_text())
            b=next(r for r in log['history'] if r['step']==log['step'])
            logs.append(dict(model=m,seed=s,best=log['best'],chosen=log['step'],stop=log['stop'],reason=log['reason'],
                             original=b['old_angle'],hard=b['hard_angle'],initial=log['history'][0]['loss'],last=log['history'][-1]['loss']))
    save('runs',logs)
    candidate=min([r for r in logs if r['model']=='hard'],key=lambda r:r['best'])
    (L/'selection.json').write_text(json.dumps(candidate,indent=2))
    x0,t0,meta,idx=prior()
    ix=idx['test']
    m=[meta[j] for j in ix.tolist()]
    evalset('original',x0[ix],t0[ix].cpu().numpy(),np.array([r['id'] for r in m]),np.broadcast_to(np.array([r['bottom']==192 for r in m])[:,None],(len(m),25)),None,rows,ci)
    x,t,m,sq=harddata(['test'])
    evalset('targeted',torch.from_numpy(x).cuda(),t,np.array([r['id'] for r in m]),np.ones(t.shape[:2],bool),sq,rows,ci)
    save('test',rows);save('paired',ci)
    for r in rows:
        if r['model'] in ['prior','base','hard'] and r['group'] in ('full','bend','side','bend_side','squat'):
            print(r['dataset'],r['group'],r['model'],round(r['angle'],3),round(r['yaw'],3))
if __name__=='__main__':run()
