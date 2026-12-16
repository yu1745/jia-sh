"""Apply the teacher's fixed readouts unchanged to a trained video student."""
from student import *
from interpret import diagnostics
from readout import head

@torch.inference_mode()
def run(index=0,size='S',direct=False):
    stage=stages()[index]
    folder=SAVE/(stage['name']+'_'+size)
    net=make(size,folder/'final.pt').cuda().eval()
    weight=torch.load(folder/'direct.pt' if direct else SAVE/'readout.pt',map_location='cpu',weights_only=True)
    temporal=head()
    temporal.load_state_dict(weight['tiny13'])
    temporal.eval()
    result={}
    for domain in ('indoor','real'):
        if domain=='indoor':
            x=load(np.arange(D,L))
            y=truth[D:L,:,:32];mask=np.ones(y.shape[:2],bool)
        else:
            x=features('C')
            y=REAL[:,:,:32];mask=PAIRED['valid']
        z=torch.cat([net(b.cuda(),standardized=True).cpu() for b in x.split(16)]).reshape(len(x),60,4,32).mean(2)
        result[domain]={}
        for key,w in weight.items():
            if key=='tiny13':out=temporal(z.transpose(1,2)).transpose(1,2)
            else:
                r=(int(key[6:])-1)//2
                ix=torch.arange(60)[:,None]+torch.arange(-r,r+1)
                a=z[:,ix.clamp(0,59)].flatten(2)
                out=a@w[:-1]+w[-1]
            q=out.clamp(-1,1).repeat_interleave(4,dim=1).numpy()
            v=diagnostics(q,y,mask)
            active=[r for r in v.values() if r['positive']]
            rec=dict(macro=float(np.mean([r['f1'] for r in active])),
                     ap=float(np.mean([r['ap'] for r in active])),actions=v)
            result[domain][key]=rec
            print(domain,key,round(rec['macro'],4),round(rec['ap'],4),flush=True)
    dump(folder/('direct_eval.json' if direct else 'readout.json'),result)
if __name__=='__main__':
    torch.set_num_threads(3)
    run(int(sys.argv[1]),sys.argv[2],'--direct' in sys.argv)
