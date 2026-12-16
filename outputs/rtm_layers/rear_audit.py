from pathlib import Path
import cv2,numpy as np,json
L=Path(__file__).resolve().parent/'rear'
B=L.parents[2]/'work/rtm_layers/rear'
p=json.loads((L/'plan.json').read_text())
t=np.load(B/'labels.npy')
v=np.load(B/'valid.npy')
yaw=np.rad2deg(np.arctan2(t[:,:,5],t[:,:,11]))
mask=(abs(yaw)>=135)&v
assert mask.any(1).all()
rows=[]
for kind in ('natural','edge','rotated','brief'):
    tiles=[]
    for i,c in enumerate(p):
        if c['role']!='test' or c['kind']!=('natural' if kind=='edge' else kind):continue
        if kind=='natural' and mask[i].sum()<8:continue
        if kind=='edge' and mask[i].sum()>3:continue
        frame=np.flatnonzero(mask[i])[int(mask[i].sum()/2)]
        if not (B/f'rgb/{i}.npy').exists():continue
        img=np.load(B/f'rgb/{i}.npy')[frame,:,:,::-1].copy()
        cv2.rectangle(img,(0,0),(107,16),(40,32,25),-1)
        cv2.putText(img,f"{yaw[i,frame]:+.0f}   {int(mask[i].sum())}/25",(3,12),cv2.FONT_HERSHEY_SIMPLEX,.35,(220,235,255),1,cv2.LINE_AA)
        tiles.append(img)
        if len(tiles)==6:break
    rows.append(np.hstack(tiles))
cv2.imwrite(str(L/'samples.jpg'),np.vstack(rows))
