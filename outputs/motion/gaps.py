from motion import *
def fill(inputs):
    local,v,mask=inputs
    t=torch.arange(local.shape[1],device=dev)[None].expand(len(local),-1)
    left=t.masked_fill(mask,0).cummax(1).values
    right=t.masked_fill(mask,t.shape[1]-1).flip(1).cummin(1).values.flip(1)
    def take(idx):return local.gather(1,idx[:,:,None].expand_as(local))
    u=((t-left)/(right-left).clamp_min(1)).unsqueeze(-1)
    return torch.lerp(take(left),take(right),u),v,mask
def train_gap(steps=5400):
    torch.manual_seed(614)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    ds=bank(TRAIN);j0,p0,r0=fixed(11)
    model=TokenNet().to(dev)
    weights=torch.load(H/'transformer.pt',map_location=dev,weights_only=True)
    model.load_state_dict(weights['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=.00022,weight_decay=.02,fused=True,capturable=True)
    B=32;t=torch.arange(T,device=dev)[None]
    def step():
        opt.zero_grad(set_to_none=True)
        j,p,r=batch(ds,B)
        start=torch.randint(1,23,(B,1),device=dev)*4
        stop=start+4*torch.randint(0,7,(B,1),device=dev)
        mask=(t>=start)&(t<stop)
        q,a=model(*fill(observe(j,torch.rand(B,1,1,1,device=dev)*.024,mask)))
        dr=a-six(r);dp=q-p;wt=1+3*mask.unsqueeze(2).float()
        loss=(dr.abs()*wt).mean()*2+(dp.abs()*wt).mean()*4+.45*dr.diff(dim=1).abs().mean()+.3*(normed(q)-normed(p)).abs().mean()+2*dp.diff(dim=1).abs().mean()
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        return loss.detach()
    for _ in range(10):loss=step()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):loss=step()
    best=float('inf');log=[]
    for i in range(11,steps+1):
        g.replay()
        if i%600==0:
            with torch.no_grad(),torch.random.fork_rng():
                torch.manual_seed(911)
                mask=torch.zeros(j0.shape[:2],dtype=torch.bool,device=dev);mask[:,48:60]=True
                q,a=model(*fill(observe(j0,.012,mask)))
                err=angle(ortho(a),r0);m=(normed(q)-normed(p0)).abs().mean().item()
                e=err.mean().item();gap=err[:,48:60].mean().item()
                row=[i,loss.item(),e,gap,m];print(row,flush=True);log.append(row)
                score=e+.5*gap+30*m
                if score<best:
                    best=score
                    torch.save(dict(model=model.state_dict(),step=i,train=TRAIN,dev=DEV),H/'gap_transformer.pt')
    with open(H/'gap_loss.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow(['step','loss_batch','dev_rotation_deg','dev_gap_deg','dev_norm_xyz_mae']);w.writerows(log)
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):train_gap()
