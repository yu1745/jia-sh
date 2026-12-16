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
for d in data.values():
 x=np.loadtxt(o/f"training/depth_{d['frame']}.csv",skiprows=1,delimiter=',')
 b=np.array(d['split']['b'])
 assert np.allclose(b[:,0],x[:,2],atol=2e-5)
 b[:,0]=x[:,3]
 d['depth']=dict(b=b.tolist(),err=d['split']['err'],dist=np.linalg.norm(b[:,:3]-np.array(d['a'])[:,:3],axis=1).tolist())
 d.pop('hybrid',None);d.pop('fusion',None);d.pop('pose',None)
s=(o/'multiview.html').read_text(encoding='utf8')
s=s[:s.index('const data=')]+ 'const data=__DATA__'+s[s.index(", $=s=>document.getElementById"): ]
s=s[:s.index('<select id="clip"')]+'''<select id="clip"><option value="2160">11.vmd · 第 2160 帧起</option><option value="4500">11.vmd · 第 4500 帧起</option><option value="5940">11.vmd · 第 5940 帧起</option><option value="11">11.vmd · 第 2450 帧起</option><option value="12">12.vmd · 第 1720 帧起</option><option value="4800">12.vmd · 第 4800 帧起</option></select><select id="version"><option value="depth">独立深度分支</option><option value="split">旧版位移 + 双路旋转</option></select>'''+s[s.index('<button id="skeleton"'):]
s=s.replace('双路融合对照','前后位移对照').replace('id>=12?12:id','[2160,4500,5940].includes(id)?11:id>=12?12:id').replace("id===11?'留出测试':'开发验证'","[2160,4500,5940].includes(id)?'大幅移动':'开发验证'")
s=s.replace("text('位置误差'","text('前后误差'").replace('d.dist[i].toFixed(2)','Math.abs(d.a[i][0]-d.b[i][0]).toFixed(2)')
(o/'depth.html').write_text(s.replace('__DATA__',json.dumps(data)),encoding='utf8')
js=Path('multiview.cjs').read_text().replace('multiview','depth').replace("'pose','hybrid','fusion','split'","'split','depth'").replace('[12,4800,11]','[12,4800,11,5940,4500,2160]')
Path('depth.cjs').write_text(js)
