from motion import *
from gaps import fill
def load_net(kind):
    m=TokenNet(kind.endswith('transformer')).to(dev)
    ck=torch.load(H/f'{kind}.pt',map_location=dev,weights_only=True)
    assert not (set(ck['train']+ck['dev'])&set(TEST))
    m.load_state_dict(ck['model'])
    return m.eval()
def predict(m,obs):
    if m is None:return geometry(*obs)
    p,a=m(*obs)
    return p,ortho(a)
@torch.no_grad()
def run():
    torch.set_num_threads(3)
    nets=dict(geometry=None,patch_mlp=load_net('patch_mlp'),transformer=load_net('transformer'))
    nets["mlp_interp"]=nets["patch_mlp"]
    nets['gap_transformer']=load_net('gap_transformer')
    rows=[]
    for k in TEST:
        j,p,r=fixed(k)
        for task in ('clean','noise','gap'):
            torch.manual_seed(1000+k)
            mask=torch.zeros(j.shape[:2],dtype=torch.bool,device=dev)
            if task=='gap':mask[:,48:60]=True
            obs=observe(j,0. if task=='clean' else .012,mask)
            for name,m in nets.items():
                q,a=predict(m,fill(obs) if name=='gap_transformer' else obs)
                if name=="mlp_interp" and task=="gap":
                    u=torch.arange(1,13,device=dev)[None,:,None]/13
                    q[:,48:60]=torch.lerp(q[:,47:48],q[:,60:61],u)
                    a[:,48:60]=ortho(torch.lerp(six(a[:,47:48]),six(a[:,60:61]),u))
                e=angle(a,r)
                t=p-p[:,:1]
                err=(normed(q)-normed(t)).abs().mean((0,1))
                row=[k,task,name,len(q)*T,e.mean().item(),e[:,48:60].mean().item(),err.mean().item(),(q-t).abs().mean().item()/.105,*err.tolist()]
                rows.append(row)
                assert np.isfinite(row[3:]).all()
                if name=='gap_transformer' and task=='gap':
                    tok=m.tokens(*fill(obs))
                    np.savez_compressed(H/f'tokens_{k}.npz',pose=tok[:,:,0].cpu().numpy(),motion=tok[:,:,1].cpu().numpy(),mask=mask.cpu().numpy())
                if task=='clean' and m is None:assert row[7]<.001
    for task in ('clean','noise','gap'):
        for name in nets:
            group=np.array([r[3:] for r in rows if r[1:3]==[task,name]])
            print(task,name,np.round(np.average(group[:,1:],axis=0,weights=group[:,0]),4))
    with open(H/'metrics.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow('id task model n rotation_deg center12_deg norm_mae pos_mae_mmd norm_y norm_z norm_x'.split());w.writerows(rows)
if __name__=='__main__':run()


