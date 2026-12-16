from rtm_eval import *
import base64,cv2
db=json.loads((W/'tcnplay.json').read_text())
d=np.load(H.parent/'rtm_video.npz')
f=np.arange(1720,1900)
a,b,dist,e=score(12,f,d['xyz'],d['R'])
np.savetxt(W/'fullframe_ref.csv',np.c_[f,a,b,dist,e],header='frame,x,y,z,roll,pitch,yaw,pred_x,pred_y,pred_z,pred_roll,pred_pitch,pred_yaw,dist,angle',delimiter=',',comments='')
u=fetch()[12][0]
g=(u[:,:34].reshape(-1,17,2)-d['box'][:,None,:2])/d['box'][:,None,2:]*224+112
images=[]
cap=cv2.VideoCapture(str(H.parent/'rtm_input.mp4'))
for cx,cy,L in d['crops']:
    ok,img=cap.read();assert ok
    mat=np.array([[L/224,0,cx-L/2],[0,L/224,cy-L/2]])
    patch=cv2.warpAffine(img,mat,(224,224),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    images.append(base64.b64encode(cv2.imencode('.jpg',patch)[1]).decode())
cap.release()
db['12']['full']=dict(b=b.tolist(),dist=dist.tolist(),err=e.tolist(),images=images,gt=g.tolist(),det=d['points'].tolist(),act=[0]*180)
db['12']['auto2'].update(images=images,gt=g.tolist(),det=d['points'].tolist())
for k in db:
    for name in ['old','oldist','olddist','olderr','pose','poseerr','posedist']:
        db[k].pop(name,None)
s=(W/'fixed.tpl').read_text(encoding='utf8')
s=s[:s.index('<select id="version"')]+"""<select id="version"><option value="auto2">新版 · 自动检测</option><option value="full">旧版 · 自动检测</option><option value="net2">新版 · 固定框</option><option value="aligned">旧版 · 固定框</option><option value="direct">直接输入</option><option value="gate">上身辅助</option><option value="rgb">辅助 + DINO</option><option value="ideal">理想投影</option></select><button id="skeleton">隐藏关节</button>"""+s[s.index('<button id="prev"'):]
s=s.replace('六轴修正对照','重训对照').replace('模型输入','人体裁剪').replace(' c.drawImage(ims[i],45,230,340,340)',""" c.drawImage(ims[i],45,230,340,340)
 const pt=([x,y])=>[45+x*340/224,230+y*340/224]
 const det=d.det[i],gt=d.gt[i]
 if($('skeleton').textContent==='隐藏关节'){
  c.save();c.beginPath();c.rect(45,230,340,340);c.clip()
  for(let [m,n] of [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]]){
    line([pt(gt[m]),pt(gt[n])],'#00586c',2)
    line([pt(det[m]),pt(det[n])],'#ff8b16',2.4)
  }
  for(let k=5;k<17;k++){
    dot(...pt(gt[k]),'#003645',4.5);dot(...pt(gt[k]),'#5aefff',3.3)
    dot(...pt(det[k]),'#6e2700',4);dot(...pt(det[k]),'#ff982e',2.8)
  }
  c.restore()
 }
 text('● 参考投影',65,208,17,ink,1);text('● RTMPose',222,208,17,orange,1)
 text('髋点得分 '+((det[11][2]+det[12][2])/2).toFixed(2)+'    肩点得分 '+((det[5][2]+det[6][2])/2).toFixed(2),215,690,17,gray,0,'center')
 if(['gate','rgb'].includes($('version').value))text('上身辅助权重 '+(100*d.act[i]).toFixed(0)+'%',215,722,17,navy,1,'center')""")
s=s.replace("text($('version').value==='pose'?'仅模拟二维关节':'RGB + 模拟二维关节'","text(['auto2','full'].includes($('version').value)?'YOLOX 自动人体框':'渲染器提供裁剪框'")
s=s.replace("imgs=data[key].images.map","imgs=data[key].images.map")
s=s.replace('id=key;ims=imgs;t=0;swap();draw(0);',"""id=key;normal=imgs;
 $('version').options[0].disabled=$('version').options[1].disabled=key!==12
 if(key!==12&&['auto2','full'].includes($('version').value))$('version').value=$('version').value==='auto2'?'net2':'aligned'
 if(key===12){
 full=data[key].full.images.map(b=>{let im=new Image();im.src='data:image/jpeg;base64,'+b;return im})
 await Promise.all(full.map(im=>im.decode()));if(token!==gen)return
 }
 t=0;swap();draw(0);""")
s=s[:s.index('function swap(){')]+"""let normal,full
$('skeleton').onclick=()=>{$('skeleton').textContent=$('skeleton').textContent==='隐藏关节'?'显示关节':'隐藏关节';draw(i)}
function swap(){
 const x=data[id],m=$('version').value
 ims=(m==='full'||m==='auto2')?full:normal;d={...x,...x[m]};draw(i)
}
"""+s[s.index("$('version').onchange"):]
(H.parent/'retrained.html').write_text(s.replace('__DATA__',json.dumps(db,allow_nan=False)),encoding='utf8')
js=(W/'fixed.cjs').read_text().replace('fixed','retrained')
js=js[:js.index("await p.selectOption('#version'")]+"""for(const m of ['ideal','aligned','direct','gate','rgb','full','net2','auto2'])await p.selectOption('#version',m)
"""+js[js.index('for(let id of'):]
(W/'retrained.cjs').write_text(js)
