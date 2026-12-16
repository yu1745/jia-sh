from pathlib import Path
import numpy as np,json,cv2,subprocess,sys
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
sys.path.insert(0,str(H.parent/'rgb'))
from lens import curtain
def main():
    jobs=json.loads((H.parent/'portrait_gpu/jobs.json').read_text())
    for c in jobs:
        r=np.random.default_rng(c['seed']+773)
        c.update(wear=str(r.choice([w for w in ['01','07','08'] if w!=c['wear']])),black=not c['black'],sleeve=str(r.choice(['0','.135','.087'])),pants=str(r.choice(['0','.42','.54','.665'])),tint=int(r.choice([0xffffff,0x93bdff,0xfbceab,0xf5c1f3])),az=r.uniform(-3,3),key=r.uniform(1,3.8),ambient=r.uniform(1.3,2.4),light=int(r.choice([0xffdbb0,0xfffaff,0xb4dcff])))
        cv2.imwrite(str(W/f"pretrain/{c['seed']}_bg.png"),curtain(c,r,False))
    (H/'second.json').write_text(json.dumps(jobs,indent=1))
    js=(W/'portrait_worker.cjs').read_text().replace('../outputs/portrait_gpu/jobs.json','../outputs/visual_pretrain/second.json').replace("'portrait_gpu/'+c.seed","'pretrain/'+c.seed").replace("'rgb/'+mode+c.seed","'pretrain/'+c.seed")
    (W/'second.cjs').write_text(js)
    subprocess.run(['node','second.cjs','portrait'],cwd=W,check=True)
if __name__=='__main__':main()
