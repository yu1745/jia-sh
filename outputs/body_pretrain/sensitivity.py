from propagate import *
@torch.no_grad()
def main():
    torch.set_num_threads(3)
    head=load_net('gap_transformer')
    j,p,r=map(tensor,list(zip(*(inputs(c) for c in jobs))))
    c=center(j)
    gt=(j-c.unsqueeze(2)).repeat(6,1,1,1)
    c=c.repeat(6,1,1);r=r.repeat(6,1,1,1)
    rows=[];exceptions=[]
    for tag in sys.argv[1:] or ['warm','plain','joint']:
        x=tensor(np.concatenate([load(tag,s)[0].reshape(-1,100,17,3) for s in SEEDS]))
        for source,path in [('true',c),('constant',torch.zeros_like(c))]:
            p0,r0=runhead(head,x,path);e0=angle(r0,r)
            for name,ids in [('ends',[9,10,15,16]),('limbs',[7,8,9,10,13,14,15,16]),('torso',[5,6,11,12])]:
                q=x.clone();q[:,:,ids]=gt[:,:,ids]
                p1,r1=runhead(head,q,path);e1=angle(r1,r)
                a=angle(r1,r0)
                rows.append([tag,source,name,a.numel(),int((a>5).sum()),int((a>10).sum()),float(a.mean()),float(a.quantile(.99)),float(a.max()),float(e0.mean()),float(e1.mean()),float((p1-p0).abs().mean()*1000)])
                if name=='ends' and source=='true':
                    for i,f in (a>5).nonzero().tolist():
                        cfg=jobs[i%32]
                        exceptions.append([tag,SEEDS[i//64],(i//32)%2,cfg['id'],cfg['start']+f,i%32,f,float(a[i,f]),float(e0[i,f]),float(e1[i,f])])
    save('sensitivity','method trajectory repair count over5 over10 mean_shift p99 max_shift raw_error fixed_error shift_mm',rows)
    save('exception_frames','method seed variant vmd frame clip offset shift_deg before_deg after_deg',exceptions)
    for row in rows:
        if row[2]=='ends':print(row)
if __name__=='__main__':main()
