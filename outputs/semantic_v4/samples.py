"""Only cached RGB features for verification, no model fitting or inference head."""
from rigs import *
import sys,csv
sys.path.insert(0,str(H.parent/'semantic_v3'))
import sample_train as replay
import sample_view as view
S=P/'samples'
S.mkdir(exist_ok=True)
O=H/'samples'
O.mkdir(exist_ok=True)
data=np.load(P/'all.npz')
y=data['labels'][:N]
old=orig['labels'][:N]
keep=data['keep']
def select():
    used=set()
    rows=[]
    def add(title,i,m):
        used.add(jobs[i]['id'])
        rows.append((title,int(i),m[i]))
    def top(title,m,signal,dual=True):
        pos=(m&(signal>0)).sum(1);neg=(m&(signal<0)).sum(1)
        values=(np.minimum(pos,neg) if dual else 0)+.12*m.sum(1)
        i=next(i for i in keep[np.argsort(-values[keep],kind='stable')] if jobs[i]['id'] not in used)
        add(title,i,m)
    hip=y[:,:,13];ch=y[:,:,7];low=y[:,:,3];side=y[:,:,2];tilt=y[:,:,15]
    turn=abs(y[:,:,10])>.35
    add('隔离 · 坐姿误标',1146,abs(old[:,:,13])>=.35)
    add('保留 · 扭胯复查',942,abs(hip)>=.35)
    used.update(r['motion'] for r in view.rows)
    top('扭胯为主',(abs(hip)>=.35)&(abs(ch)<.1)&~turn,hip)
    top('扭胸为主',(abs(ch)>=.35)&(abs(hip)<.1)&~turn,ch)
    top('低位扭胯',(abs(hip)>=.35)&(low>=.35)&~turn,hip)
    top('胸胯反向',(abs(hip)>=.27)&(abs(ch)>=.27)&(hip*ch<0)&~turn,hip,False)
    top('左右送胯',(abs(side)>=.35)&~turn,side)
    top('交替提胯',(abs(tilt)>=.35)&~turn,tilt)
    rng=np.random.default_rng(20261217)
    for i in rng.permutation(keep):
        if jobs[i]['id'] not in used:add('随机抽样 '+str(len(rows)-7),i,np.zeros_like(turn))
        if len(rows)==10:break
    return rows

@replay.torch.inference_mode()
def prepare():
    rows=select()
    replay.S=S
    replay.replay(rows)
    sys.path.insert(0,str(H.parents[1]/'checkpoint'))
    import reproduce
    enc=reproduce.core()
    results=[]
    for title,i,mask in rows:
        c=jobs[i];idx=int(data['idx'][i])
        rgb=np.load(S/f'{i}.npy')
        z=reproduce.features_rgb(enc,rgb)
        ref=replay.read([idx]).cuda()
        cos=float(replay.F.cosine_similarity(z.float(),ref.float(),dim=-1).mean())
        assert cos>.995
        r=dict(title=title,row=i,motion=c['id'],person=avatar(c),recipe=c,source_frame=c['start'],retained=i in keep,
               feature_cos=cos,focus=int(mask.sum()))
        xy,phase=view.rig(r)
        diff=(np.degrees(phase[:,::-1])-data['angles'][i]+180)%360-180
        assert np.max(abs(diff))<.01
        np.savez(S/f'{i}_trace.npz',gt=old[i],q=y[i],mask=mask,xy=xy,phase=phase)
        print(i,title,int(mask.sum()),round(cos,7))
        results.append(r)
    (O/'index.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':prepare()
