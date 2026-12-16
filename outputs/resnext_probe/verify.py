from encode import *
from train import bank
@torch.inference_mode()
def verify():
    enc=backbone()
    mean,std=inputnorm()
    result=[]
    chosen=[0,N-1,N,D,D+65,D+130]
    for i in chosen:
        x=torch.from_numpy(frames(jobs[rows[i]])).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw=enc(((x.float()/255-mean)/std).permute(0,4,1,2,3).bfloat16())
            z=raw.view(60,2,84,768).float().mean(1)
        ref=bank('vjepa',i,i+1)[0].cuda().float()
        score=float(torch.nn.functional.cosine_similarity(z,ref,dim=-1).mean())
        print(i,score)
        assert score>.995
        result.append(score)
    (H/'verification.json').write_text(json.dumps(dict(rows=chosen,cosines=result)))
if __name__=='__main__':verify()
