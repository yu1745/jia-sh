from pathlib import Path
import cv2,json,numpy as np
L=Path(__file__).resolve().parent/'hard'
B=L.parents[2]/'work/rtm_layers/hard'
data=json.loads((L/'plan.json').read_text())
t=np.load(B/'labels.npy')
grounded=np.load(B/'deep_squat.npy')
rows=[]
for kind in ['bend','side','squat','combo']:
    im=[]
    for i,c in enumerate(data):
        if c['role']!='train' or c['kind']!=kind or not (B/f'rgb/{i}.npy').exists():continue
        if c['view']!=['side','oblique','reverse'][len(im)%3]:continue
        a=np.abs(np.rad2deg(np.arctan2(t[i,:,5],t[i,:,11])))
        bend=np.nan_to_num(t[i,:,12])
        good=np.ones(25,bool)
        if kind in ['squat','combo']:good&=grounded[i]
        if kind in ['bend','combo']:good&=(bend>=30)&(bend<=110)
        if kind=='side' or c['view']=='side':good&=abs(a-90)<30
        if not good.any():continue
        score=good.astype('f')*3+np.clip(bend,0,90)/90*(kind in ['combo','bend'])
        u=np.argmax(score-.002*abs(np.arange(25)-12))
        tile=np.load(B/f'rgb/{i}.npy')[u,:,:,::-1].copy()
        cv2.putText(tile,f'{kind} {i}',(4,12),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,255,255),1,cv2.LINE_AA)
        im.append(tile)
        if len(im)==6:break
    rows.append(np.hstack(im))
cv2.imwrite(str(L/'samples.jpg'),np.vstack(rows))
