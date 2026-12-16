from train import *
@torch.no_grad()
def main():
    torch.set_num_threads(3)
    teacher=load('joint','cuda').requires_grad_(False)
    x,j,c,z,u,test=dataset(teacher)
    groups=[];rows=[]
    names=sys.argv[1:] or ['base','wide_data','large']
    for name in names:
        ck=torch.load(H/(name+'.pt'),map_location='cpu',weights_only=True)
        m=TokenVideo(name.startswith('large')).cuda()
        m.load_state_dict(ck['state'])
        m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
        m.eval()
        with np.load(H/(name+'.npz')) as file:
            a,b=torch.tensor(file['pose'],device='cuda'),torch.tensor(file['velocity'],device='cuda')
            pred=m(test[:8].float()/127.5-1)
            assert torch.allclose(pred[0],a[:8],atol=.0002) and torch.allclose(pred[1],b[:8],atol=.002)
            est,path=unpack(a,b,teacher)
            assert (path-torch.tensor(file['path'],device='cuda')).abs().max()<1e-5
            assert b[:,0,:3].abs().max()==0
            def hips(joints,track):
                h=joints[:,:,11:13].mean(2)+track
                return h-h[:,:1]
            truth=hips(j[16:48],c[16:48]).repeat(2,1,1)
            error=1000*(hips(est,path)-truth).abs().mean(1)
            zero=1000*truth.abs().mean(1)
            peak=truth[:,:,2].abs().amax(1)*1000
            out=np.column_stack([file['metrics'],error.cpu().numpy(),zero.cpu().numpy(),peak.cpu().numpy()])
            assert np.isfinite(out).all()
        for i,v in enumerate(out):
            rows.append([name,ck['seed'],jobs[i%32+16]['id'],i%32,i//32,*v])
        for group,mask in [('all',np.ones(64,bool)),('vmd12',np.arange(64)%32<16),('vmd15',np.arange(64)%32>=16),('active',out[:,-1]>=50),('small',out[:,-1]<50),('original',np.arange(64)<32),('alternate',np.arange(64)>=32)]:
            v=out[mask].mean(0)
            groups.append([name,ck['seed'],ck['params'],ck['step'],group,mask.sum()//(1 if group in ['original','alternate'] else 2),*v])
            if group in ['all','active']:print(name,group,ck['params'],ck['step'],np.round(v,4),flush=True)
    full=cols+' hip_horizontal_mm hip_vertical_mm hip_depth_mm zero_hip_horizontal_mm zero_hip_vertical_mm zero_hip_depth_mm hip_peak_depth_mm'
    for tag,keys,items in [('summary','name seed params step subset windows ',groups),('windows','name seed vmd window view ',rows)]:
        with (H/(tag+'.csv')).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow((keys+full).split());writer.writerows(items)
if __name__=='__main__':main()
