import cv2,numpy as np,json
from pathlib import Path
P=Path('work/scale10k')
frames=[]
for k in range(6):
    x=np.load(P/f's{k:03}.npy',mmap_mode='r')
    jobs=json.loads((P/f's{k:03}.json').read_text())['jobs']
    for i in [3,67]:
        c=jobs[i];a=c['theta'];co,si=np.cos(a),np.sin(a)
        j=np.fromfile(P/f"{c['id']}.bin",'f').reshape(-1,17,3)[c['start']+48]
        j=(j-c['delta'])@np.array([[co,0,-si],[0,1,0],[si,0,co]])+[-c['offset'],-c['height'],c['distance']]
        p=np.arctan2(c['aim']-c['height'],c['distance'])
        co,si=np.cos(p),np.sin(p)
        v=j@np.array([[1,0,0],[0,co,si],[0,-si,co]])
        u=.5+v[:,:2]*[16/9,-1]/(v[:,2:]*2*np.tan(np.deg2rad(c['fov']/2)))
        im=x[i,12,:,:,:3][:,:,::-1].copy()
        for xy in u:cv2.circle(im,tuple((xy*[108,192]+[2,0]).astype(int)),2,(10,240,240),-1)
        frames.append(im)
cv2.imwrite('outputs/scale10k/alignment.jpg',np.vstack([np.hstack(frames[i:i+6]) for i in [0,6]]))
plan=json.loads((P/'plan.json').read_text())
print(len(plan),len(set((c['id'],c['start']) for c in plan)),len(set(c['id'] for c in plan)))
