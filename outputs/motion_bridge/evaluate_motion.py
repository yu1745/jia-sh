"""Report held-out 3D direction metrics separately from downstream semantic axes."""
from motion import *
def paired():
    a=np.load(P/'emokine.npz')
    j=torch.tensor(a['j'],device=D)
    k=torch.tensor(a['kp'],device=D)
    v=torch.tensor(a['valid'],device=D)
    src=torch.tensor(a['visible'],device=D)
    c=k[...,2].clamp(0,1)
    xy=k[...,:2]*k.new_tensor([1,-1])
    good=(c[:,:,[0,1,6,7]].amin(-1)>.60)&((c>.57).sum(-1)>=10)&src
    return j,xy,c,v,src,good,a['seq'],a['keys']
def metrics(teacher,z,target,d,v):
    y=teacher.decode(z)
    a=angles(y,d)
    mask=v.reshape(len(z),60,4).all(2)
    result=dict(n_clips=len(v),frames=int(v.sum()),mae=float(a[v].mean()),arms=float(a[:,:,:4][v].mean()),
         legs=float(a[:,:,4:8][v].mean()),trunk=float(a[:,:,8:][v].mean()),depth_direction=float((y[...,2]-d[...,2]).abs()[v].mean()),
         clean_cos=float(F.cosine_similarity(z,target,dim=-1)[mask].mean()),
         shifted_cos=float(F.cosine_similarity(z,target.roll(15,1),dim=-1)[mask & mask.roll(15,1)].mean()))
    # Every candidate shares the same valid support, so padding cannot identify a clip.
    common=mask.all(0)
    def motion(t):
        t=t[:,common]
        return F.normalize((t-t.mean(1,keepdim=True)).flatten(1),dim=-1)
    q=motion(z);t=motion(target)
    result['common_tokens']=int(common.sum())
    assert result['common_tokens']>=4
    result['retrieval_top1']=float(((q@t.T).argmax(1)==torch.arange(len(q),device=D)).float().mean())
    result['each']=[round(float(ai[vi].mean()),3) for ai,vi in zip(a,v)]
    return result
@torch.inference_mode()
def run(suffix=''):
    torch.manual_seed(4801)
    teacher=frozen('teacher'+suffix+'.pt')
    clean=load2('clean.pt')
    robust=load2('robust'+suffix+'.pt')
    out={}
    bank=loadbank('test')
    j,st=bank
    x=j[st[:,None]+torch.arange(240,device=D)].float()
    # Do not let the teacher see a different view than its student.
    x=rotate(x,(torch.rand(len(x),1,1,device=D)-.5)*math.tau)
    d=directions(x)
    q=torch.cat([teacher.tokens(a) for a in d.split(96)])
    for name,p in [('projection',project(x)),('degraded',project(x,True))]:
        for model,net in [('clean',clean),('robust',robust)]:
            if suffix and model=='clean':continue
            z=torch.cat([net(a) for a in p.split(96)])
            m=metrics(teacher,z,q,d,torch.ones_like(x[:,:,0,0],dtype=torch.bool))
            m.pop('each')
            out[name+'_'+model]=m
    j,xy,c,v,src,good,seq,keys=paired()
    q=teacher.tokens(directions(j))
    for group,idx in [('train',seq<=6),('dev',seq==7),('test',seq>=8)]:
        for name,z in [('teacher',q),('clean',clean(inputs2(xy,c))),('clean_ones',clean(inputs2(xy,torch.ones_like(c)))),('robust',robust(inputs2(xy,c)))]:
            if suffix and name.startswith('clean'):continue
            m=metrics(teacher,z[idx],q[idx],directions(j[idx]),v[idx])
            ang=angles(teacher.decode(z[idx]),directions(j[idx])).mean(2)
            m['high']=float(ang[(v&good)[idx]].mean())
            m['low']=float(ang[(v&~good)[idx]].mean()) if (v&~good)[idx].any() else None
            m['coverage']=float(good[idx][v[idx]].float().mean())
            out[group+'_'+name]=m
    for name,m in out.items():print(name,*[round(m[k],3) for k in ['mae','arms','clean_cos','shifted_cos','retrieval_top1']])
    (HERE/f'motion_test{suffix}.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else '')
