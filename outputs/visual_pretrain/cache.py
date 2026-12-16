from render import H,W
import numpy as np,cv2,json,torch,time,subprocess
from concurrent.futures import ThreadPoolExecutor
P=W/'pretrain'
jobs=json.loads((H.parent/'portrait_gpu/jobs.json').read_text())
second=json.loads((H/'second.json').read_text())
def read(arg):
    i,b=arg;c=jobs[i]
    path=(P if b else W/'portrait_gpu')/(str(c['seed'])+'.png')
    for _ in range(90):
        if path.exists():break
        time.sleep(1)
    a=cv2.imread(str(path))
    x=a.reshape(10,256,10,144,3).transpose(0,2,1,3,4).reshape(100,256,144,3)
    edge=np.concatenate((x[:,0],x[:,-1],x[:,:,0],x[:,:,-1]),1)
    return x[:,:,:,::-1].copy(),(np.ptp(edge,axis=0)>6).any()
def main():
    cv2.setNumThreads(1)
    print(torch.cuda.get_device_name(),flush=True)
    for b in [0,1]:
        out=np.lib.format.open_memmap(P/f'v{b}.npy',mode='w+',dtype='uint8',shape=(336,25,192,112,12))
        todo=list(range(336))
        for attempt in range(3):
            bad=[]
            with ThreadPoolExecutor(4) as pool:
                for i,(rgb,touch) in zip(todo,pool.map(read,[(i,b) for i in todo])):
                    if touch:bad.append(i);continue
                    a=torch.from_numpy(rgb).cuda().permute(0,3,1,2)
                    a=torch.nn.functional.pad(torch.nn.functional.interpolate(a.float(),size=(192,108),mode='bilinear',align_corners=False),(2,2,0,0),value=127)
                    out[i]=a.permute(0,2,3,1).reshape(25,4,192,112,3).permute(0,2,3,1,4).reshape(25,192,112,12).round().byte().cpu().numpy()
            print('view',b,'border',len(bad),flush=True)
            if not bad:break
            assert b==1
            for i in bad:
                for k in ['wear','pants','sleeve']:second[i][k]=jobs[i][k]
            (H/'second.json').write_text(json.dumps(second,indent=1))
            (P/'retry.json').write_text(json.dumps([second[i] for i in bad]))
            js=(W/'second.cjs').read_text().replace('../outputs/visual_pretrain/second.json','pretrain/retry.json').replace("if(fs.existsSync(f+'.png'))continue","")
            (W/'second_retry.cjs').write_text(js)
            subprocess.run(['node','second_retry.cjs','portrait'],cwd=W,check=True)
            todo=bad
        assert not bad
        out.flush()
if __name__=='__main__':main()
