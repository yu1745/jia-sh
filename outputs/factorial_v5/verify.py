from dataset import *
import sys
sys.path.insert(0,str(O.parent/'checkpoint'))
import reproduce,torch
@torch.inference_mode()
def run():
    core=reproduce.core()
    results=[]
    for i in [0,N,D,D+65,D+130,L,L+299,L+379]:
        rgb=np.load(P/f'check{i}.npy')
        x=reproduce.features_rgb(core,rgb)[0].float().cpu()
        y=torch.tensor(vjread(i)).view_as(x).float()
        score=float(torch.nn.functional.cosine_similarity(x,y,dim=2).mean())
        print(i,score)
        results.append(dict(row=i,key=keys[i],cos=score))
    (H/'verification.json').write_text(json.dumps(results,indent=2))
    assert min(r['cos'] for r in results)>.995
if __name__=='__main__':run()
