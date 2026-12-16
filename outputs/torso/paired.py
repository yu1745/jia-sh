from pathlib import Path
import numpy as np,csv
H=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((H/(name+'.csv')).open()))
data=read('rgb_clips')
rows=[]
for col in 'rot yaw nx ny nz norm'.split():
    def array(mode):
        a=[r for r in data if r['method']==mode]
        assert len(a)==192
        return np.array([float(r[col]) for r in a]).reshape(3,2,32)
    d=array('aux')-array('direct')
    rows.append([col,d.mean(),*d.mean((1,2)),d[:,:,:16].mean(),d[:,:,16:].mean(),(d.mean((0,1))<0).sum()])
with (H/'paired.csv').open('w',newline='') as h:
    w=csv.writer(h);w.writerow('metric aux_minus_direct seed551 seed907 seed177 vmd12 vmd15 improved_windows'.split());w.writerows(rows)
