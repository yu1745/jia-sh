from pathlib import Path
import numpy as np,json
import sys
sys.path.insert(0,'../outputs/training')
from multiview_eval import video,target,cv2,base64,six
o=Path('../outputs')
db=json.loads(Path('multiview.json').read_text())
data={11:db['auto2450'],12:db['auto1720'],4800:db['auto4800']}
for d in data.values():
 h,f=d['hybrid'],d['fusion']
 d['split']=dict(b=[x[:3]+y[3:] for x,y in zip(h['b'],f['b'])],dist=h['dist'],err=f['err'])
a=np.load('deep11.npz')
p,R=target(11,np.arange(5940,6120),0)
gt=np.array([r[1][:34] for r in json.loads(Path('deepview/11.json').read_text())]).reshape(-1,17,2)
gt=(gt-a['box'][:,None,:2])/a['box'][:,None,2:]*224+112
im=video(o/'deep11.mp4',a['crops'])
b=six(a['xyz'],a['R']);ref=six(p,R)
b[:,3:]-=360*np.round((b[0,3:]-ref[0,3:])/360)
err=np.degrees(np.arccos(np.clip(((R*a['R']).sum((1,2))-1)/2,-1,1)))
data[5940]=dict(frame=5940,gt=gt.tolist(),a=ref.tolist(),det=a['points'].tolist(),images=[base64.b64encode(cv2.imencode('.jpg',x)[1]).decode() for x in im],split=dict(b=b.tolist(),err=err.tolist(),dist=np.linalg.norm(a['xyz']-p,axis=1).tolist()))
a=np.load('check11.npz')
p,R=target(11,np.arange(4500,4680),0)
gt=np.array([r[1][:34] for r in json.loads(Path('checkview/11.json').read_text())]).reshape(-1,17,2)
gt=(gt-a['box'][:,None,:2])/a['box'][:,None,2:]*224+112
im=video(Path('.')/'check11.mp4',a['crops'])
b=six(a['xyz'],a['R']);ref=six(p,R)
b[:,3:]-=360*np.round((b[0,3:]-ref[0,3:])/360)
err=np.degrees(np.arccos(np.clip(((R*a['R']).sum((1,2))-1)/2,-1,1)))
data[4500]=dict(frame=4500,gt=gt.tolist(),a=ref.tolist(),det=a['points'].tolist(),images=[base64.b64encode(cv2.imencode('.jpg',x)[1]).decode() for x in im],split=dict(b=b.tolist(),err=err.tolist(),dist=np.linalg.norm(a['xyz']-p,axis=1).tolist()))
a=np.load('final11.npz')
p,R=target(11,np.arange(2160,2340),0)
gt=np.array([r[1][:34] for r in json.loads(Path('finalview/11.json').read_text())]).reshape(-1,17,2)
gt=(gt-a['box'][:,None,:2])/a['box'][:,None,2:]*224+112
im=video(Path('.')/'final11.mp4',a['crops'])
b=six(a['xyz'],a['R']);ref=six(p,R)
b[:,3:]-=360*np.round((b[0,3:]-ref[0,3:])/360)
err=np.degrees(np.arccos(np.clip(((R*a['R']).sum((1,2))-1)/2,-1,1)))
data[2160]=dict(frame=2160,gt=gt.tolist(),a=ref.tolist(),det=a['points'].tolist(),images=[base64.b64encode(cv2.imencode('.jpg',x)[1]).decode() for x in im],split=dict(b=b.tolist(),err=err.tolist(),dist=np.linalg.norm(a['xyz']-p,axis=1).tolist()))
a=np.load('visnew.npz')
p,R=target(11,np.arange(5400,5580),0)
gt=np.array([r[1][:34] for r in json.loads(Path('visview/11.json').read_text())]).reshape(-1,17,2)
gt=(gt-a['box'][:,None,:2])/a['box'][:,None,2:]*224+112
im=video(o/'visual_input.mp4',a['crops'])
b=six(a['xyz'],a['R']);ref=six(p,R)
b[:,3:]-=360*np.round((b[0,3:]-ref[0,3:])/360)
err=np.degrees(np.arccos(np.clip(((R*a['R']).sum((1,2))-1)/2,-1,1)))
data[5400]=dict(frame=5400,gt=gt.tolist(),a=ref.tolist(),det=a['points'].tolist(),images=[base64.b64encode(cv2.imencode('.jpg',x)[1]).decode() for x in im],split=dict(b=b.tolist(),err=err.tolist(),dist=np.linalg.norm(a['xyz']-p,axis=1).tolist()))
for d in data.values():
 x=np.loadtxt(o/f"training/visual_{d['frame']}.csv",skiprows=1,delimiter=',')
 for col,key in enumerate(['depth','matched','visual'],2):
    b=np.array(d['split']['b'])
    b[:,0]=x[:,col]
    d[key]=dict(b=b.tolist(),err=d['split']['err'],dist=np.linalg.norm(b[:,:3]-np.array(d['a'])[:,:3],axis=1).tolist())
 d.pop('hybrid',None);d.pop('fusion',None);d.pop('pose',None)
s=(o/'multiview.html').read_text(encoding='utf8')
s=s[:s.index('const data=')]+ 'const data=__DATA__'+s[s.index(", $=s=>document.getElementById"): ]
s=s[:s.index('<select id="clip"')]+'''<select id="clip"><option value="5400">11.vmd · 第 5400 帧起 · 起身</option><option value="2160">11.vmd · 第 2160 帧起</option><option value="4500">11.vmd · 第 4500 帧起</option><option value="5940" selected>11.vmd · 第 5940 帧起</option><option value="11">11.vmd · 第 2450 帧起</option><option value="12">12.vmd · 第 1720 帧起</option><option value="4800">12.vmd · 第 4800 帧起</option></select><select id="version"><option value="visual">骨骼 + DINO 深度</option><option value="matched">同期骨骼深度</option><option value="depth">上一版独立深度</option><option value="split">旧版位移 + 双路旋转</option></select>'''+s[s.index('<button id="skeleton"'):]
s=s.replace('双路融合对照','DINO 深度对照').replace('id>=12?12:id','[2160,4500,5940,5400].includes(id)?11:id>=12?12:id').replace("id===11?'留出测试':'开发验证'","[2160,4500,5940,5400].includes(id)?'大幅移动':'开发验证'")
s=s.replace("text('位置误差'","text('前后误差'").replace('d.dist[i].toFixed(2)','Math.abs(d.a[i][0]-d.b[i][0]).toFixed(2)')
s=s.replace("let vals=[...d.a,...d.b]","let vals=[...d.a,...d.b,...d.matched.b]").replace(" for(let [s,col,dash] of [[d.a,ink", """ if(k===0&&$('version').value==='visual'){
    line(d.matched.b.map((v,j)=>[X(j),Y(v[0])]),'#8057bd',2,[3,4])
    text('紫线 · 同期骨骼',x+141,y+27,15,'#8057bd',1)
 }
 for(let [s,col,dash] of [[d.a,ink""")
(o/'visual_depth.html').write_text(s.replace('__DATA__',json.dumps(data)),encoding='utf8')
js=Path('multiview.cjs').read_text().replace('multiview','visual_depth').replace("'pose','hybrid','fusion','split'","'split','depth','matched','visual'").replace('[12,4800,11]','[12,4800,11,5940,4500,2160,5400]')
Path('visual_depth.cjs').write_text(js)

