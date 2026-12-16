from pretrain import *
@torch.no_grad()
def main():
    rows=[]
    arrays=[np.load(P/f'v{i}.npy',mmap_mode='r')[16:48] for i in [0,1]]
    # 3 non-overlapping 32-frame spans in each of the 32 held-out clips.
    for seed in [551,907,177]:
        for method in ['random','contrast','joint']:
            torch.manual_seed(seed)
            m=SSL()
            if method!='random':m.load_state_dict(torch.load(H/f'{method}{seed}_ssl.pt',weights_only=True,map_location='cpu'))
            m=m.cuda().eval()
            def embed(x):
                z=[]
                for b in x.split(8):
                    mask=torch.zeros(len(b),4,12,7,1,dtype=torch.bool,device='cuda')
                    z.append(m(b,mask)[0])
                return torch.cat(z)
            for offset in [0,8,16]:
                x,y=[torch.tensor(a[:,offset:offset+8],device='cuda').float()/127.5-1 for a in arrays]
                rev=y.reshape(32,8,192,112,4,3).flip([1,4]).reshape_as(y)
                a,b,c=map(embed,[x,y,rev])
                sim=a@b.T;back=a@c.T
                match=(sim.argmax(1)==torch.arange(32,device='cuda')).float().mean()
                direction=(sim.diag()>back.diag()).float().mean()
                hard=(torch.cat([sim,back],1).argmax(1)==torch.arange(32,device='cuda')).float().mean()
                rows.append([method,seed,offset*4,float(match),float(direction),float(hard)])
    with open(H/'order.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow('method seed offset matched32 forward_over_reverse matched64'.split());w.writerows(rows)
    for k in ['random','contrast','joint']:print(k,np.mean([r[-3:] for r in rows if r[0]==k],0))
if __name__=='__main__':main()
