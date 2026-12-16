from train import *
if __name__=='__main__':
    torch.set_num_threads(4)
    start=time.perf_counter()
    with torch.cuda.stream(torch.cuda.Stream()):
        teacher=load('joint','cuda').requires_grad_(False)
        val,test=validation(teacher)
        fit('spatial26',teacher,val,test,10000)
        elapsed=time.perf_counter()-start
        ck=torch.load(P/'spatial26_last.pt',map_location='cpu',weights_only=True)
        assert ck['step']==10000
        atomic(H/'spatial26_10000.pt',dict(state=ck['model'],params=sum(p.numel() for p in TokenVideo().parameters()),seed=SEED,step=10000,dims=ck['dims']))
        m=TokenVideo().cuda();m.load_state_dict(ck['model'])
        m.stem.to(memory_format=torch.channels_last);m.visual.to(memory_format=torch.channels_last)
        scores=evaluate(m,*test,teacher,'spatial26_10000')
        atomic(H/'test_10000.json',dict(step=10000,seconds=elapsed,**dict(zip(cols.split(),scores))))
        atomic(H/'status.json',dict(model='spatial26',steps=10000,checkpoint=10000,finished_10k=True,seconds=elapsed))
        print('TEST',scores,elapsed,flush=True)
