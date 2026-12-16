from embedding import *
m=torch.load(OUT/'continuous.pt',weights_only=True,map_location=dev)
np.savez(OUT/'basis.npz',mean=m['mean'].cpu().numpy(),basis=m['basis'].cpu().numpy())
j=torch.cat([windows(original(k),180) for k in TEST])
u=torch.ones(len(j),device=dev)
assert (synth(j,u,u,u*0,u)-(j[:,:120]-j[:,:1,11:13].mean(2,keepdim=True))).abs().max()<1e-5
peak=tilt(j[:,:120]).amax(1).rad2deg()
sel=(peak>=20)&(peak<100)
print('selected',sel.sum(),len(j),peak.max())
with open(OUT/'sweep.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['scale','windows','target_peak_deg','decoded_peak_deg','peak_mae_deg'])
    seq=[]
    for b in [.5,.625,.75,.875,1.,1.125,1.25]:
        x=synth(j,u,u*b,u*0,u)
        y=decode(*encode(x,m),m)
        t=tilt(x).amax(1).rad2deg()[sel]
        a=tilt(y).amax(1).rad2deg()[sel]
        seq.append(a)
        row=[b,len(a),t.mean().item(),a.mean().item(),(a-t).abs().mean().item()]
        print(row);w.writerow(row)
    print('non increasing',int((torch.stack(seq).diff(dim=0)<=0).sum()))
