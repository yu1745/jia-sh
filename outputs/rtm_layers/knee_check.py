"""Audit the minimum knee clearance and show a reproducible diagnostic batch."""
from knee_data import P,A,np,json,jobs
import cv2
data=json.loads((A/'windows.json').read_text())
ok=[r for r in data if r['bottom']<192]
assert all(r['bottom']==192 for r in data if r['low'])
for key in ['max_knee','observed']:
    print(key,'minimum margin',min(r['bottom']-r[key] for r in ok))
tiles=[]
for group in [sorted(ok,key=lambda r:r['bottom']-r['max_knee'])[:6],
              sorted(ok,key=lambda r:r['bottom'])[::len(ok)//6][:6],
              sorted([r for r in data if r['low']],key=lambda r:abs(r['min_hip']-.46))[:6]]:
    row=[]
    for r in group:
        i=r['i'];c=jobs[i]
        j=np.memmap(P.parent/f"sixh/motion/{c['id']}.bin",'f','r',offset=c['start']*204,shape=(100,17,3))[::4]
        th=c['theta'];d=c['distance']
        depth=d+(j[:,:,2]-c['delta'][2])*np.cos(th)-(j[:,:,0]-c['delta'][0])*np.sin(th)
        y=96+(c['height']-j[:,:,1])*192*d/(depth*c['span'])
        idx=j[:,11:13,1].mean(1).argmin() if r['low'] else y[:,13:15].max(1).argmax()
        f=np.load(P/f'frames/{i}.npy')[idx,:,:,::-1].copy()
        h=r['bottom']
        if h<192:f[h:]=16;f[h]=(49,188,253)
        cv2.putText(f,f"{i}  {h}",(3,13),cv2.FONT_HERSHEY_SIMPLEX,.35,(90,255,255),1,cv2.LINE_AA)
        row.append(f)
    tiles.append(np.hstack(row))
cv2.imwrite(str(A/'audit.jpg'),cv2.resize(np.vstack(tiles),None,fx=1.5,fy=1.5))
