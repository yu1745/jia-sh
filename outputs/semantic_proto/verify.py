"""Motion-specific checks and two stationary-body arm examples, independent of RGB validation."""
from teacher import *
from scipy.ndimage import uniform_filter1d
def verify():
    cfg=config()
    j=seed.source(3)
    ref=np.tile(j[0],(180,1,1))
    # Freeze shoulders, feet, pelvis and all other joints. Use independent circular arcs for the arm.
    a=ref[:,5:7]
    left=unit(a[:,0]-a[:,1])
    spine=a.mean(1)-ref[:,11:13].mean(1)
    up=unit(spine-left*seed.dot(spine,left)[:,None])
    v=np.cross(left,up)
    results={}
    for name,signal in [('side',np.sin(np.arange(180)*np.pi/15)*1.3),('up',np.sin(np.arange(180)*np.pi/15)*1.3),
                        ('quiet',np.sin(np.arange(180)*np.pi/15)*.055),('hold',np.ones(180)*.65)]:
        axis=up if name=='up' else left
        u=axis*np.sin(signal)[:,None]+v*np.cos(signal)[:,None]
        body=ref.copy()
        for k in (0,1):
            body[:,k+7]=a[:,k]+.25*u
            body[:,k+9]=a[:,k]+.49*u
        r=score(body,cfg)
        y=r['strength'][25:-25,-2:]
        results[name]=abs(y).max(0).round(5).tolist()
        if name in ('quiet','hold'):assert np.max(abs(y))<1e-5
        else:
            c=int(name=='up')
            assert y[:,c].max()>.65 and y[:,c].min()<-.65 and abs(y[:,1-c]).max()<.01
    print(results)
    (BASE/'arm_checks.json').write_text(json.dumps(results,indent=2))
    labels=np.load(TMP/'labels.npz')
    assert labels['labels'].shape==(2001,240,21)
    # Choose examples using only training labels and quiet torso intervals.
    jobs=json.loads((TMP/'jobs.json').read_text())
    x=labels['labels'][:1764,:,:13]
    calm=uniform_filter1d(np.max(abs(x[:,:,:11]),2),19,axis=1)
    clips=[]
    for i in [11,12]:
        rank=uniform_filter1d(abs(x[:,:,i]),7,axis=1)*(1-calm)**3
        rank[:,:20]=0;rank[:,-20:]=0
        row,t=np.unravel_index(rank.argmax(),rank.shape)
        c=jobs[row];k=c['id'];f=int(t)+c['start']
        raw=seed.source(k)
        f=max(90,min(len(raw)-90,f))
        r=score(raw,cfg)
        seed.save(BASE/'examples'/str(k),r,cfg)
        s=slice(f-90,f+90);q=raw[s].copy();center=gaussian_filter1d(q[:,11:13].mean(1),12,axis=0)
        center[:,1]=np.percentile(q[:,15:,1],8)-.09;q-=center[:,None]
        pad=round(4*cfg['smoothing_s']*30)
        clips.append(dict(key=r['names'][i],id=k,start=f-90,pos=np.rint(q*1000).astype(int).tolist(),
            axes=r['axes'][s].round(5).tolist(),strength=r['strength'][s].round(5).tolist(),
            raw=np.pad(r['auto'],((pad,pad),(0,0)),mode='edge')[f-90:f+90+2*pad].round(8).tolist(),
            heading=r['heading'][s].round(7).tolist()))
        print('arm VMD',k,f,r['strength'][f,i])
    templ=(seed.H/'template.html').read_text(encoding='utf8')
    templ=templ.replace("const labels=['左右顶胸'", "const labels=['左右摆臂','上下挥臂']\nconst oldLabels=['左右顶胸'")
    templ=templ.replace('labels[i]:l','(oldLabels[i]||labels[i-11]):l')
    templ=templ.replace('s[k]).toFixed','s[k+11]).toFixed').replace("help[k]","['跟随手臂相对肩线的横向摆幅。','跟随手臂相对躯干的上下起伏。'][k]")
    templ=templ.replace('种子规则 v1','手臂种子 v2').replace('__CLIPS__',json.dumps(clips))
    (BASE/'arms.html').write_text(templ.replace('__CFG__',json.dumps(cfg,ensure_ascii=False))
        .replace('__EDIT__',(seed.H/'edit.js').read_text(encoding='utf8')),encoding='utf8')
if __name__=='__main__':verify()
