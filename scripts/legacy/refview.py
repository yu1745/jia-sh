import sys,json,base64,cv2,numpy as np
from pathlib import Path
sys.path.insert(0,'../outputs/training')
from multiview_eval import video,target,six
o=Path('../outputs')
data={}
options=[]
for start in (1500,300,3000,4200,5400):
 for side in ([1,0] if start!=5400 else [0]):
    k=11 if start==5400 else 15
    key=start*10+side
    path=Path('visnew') if k==11 else Path(f'test15/{start}_{side}')
    a=np.load(path.with_suffix('.npz'))
    p,R=target(k,np.arange(start,start+180),side*np.pi/2)
    if k==15:
        gt=np.array(json.loads(path.with_suffix('.json').read_text()))[:,:34]
        src=path.with_suffix('.mp4')
        b=six(a['xyz'],a['R'])
    else:
        gt=np.array([r[1][:34] for r in json.loads(Path('visview/11.json').read_text())])
        src=o/'visual_input.mp4'
        b=six(np.load(o/'visual_result.npz')['xyz'],a['R'])
    gt=(gt.reshape(-1,17,2)-a['box'][:,None,:2])/a['box'][:,None,2:]*224+112
    im=video(src,a['crops'])
    ref=six(p,R)
    b[:,3:]-=360*np.round((b[0,3:]-ref[0,3:])/360)
    err=np.degrees(np.arccos(np.clip(((R*a['R']).sum((1,2))-1)/2,-1,1)))
    def pred(b):return dict(b=b.tolist(),err=err.tolist(),dist=np.linalg.norm(b[:,:3]-ref[:,:3],axis=1).tolist())
    title=str(k)+'.vmd · '+('侧面' if side else '正面')+(' · 起身' if k==11 else '')
    d=dict(frame=start,title=title,gt=gt.tolist(),a=ref.tolist(),det=a['points'].tolist(),images=[base64.b64encode(cv2.imencode('.jpg',x)[1]).decode() for x in im],frozen=pred(b))
    new=np.loadtxt(o/f'training/ref{k}_{start}_{side}.csv',skiprows=1,delimiter=',')
    assert np.allclose(new[:,2],b[:,0],atol=1e-4)
    d['quality']=new[:,4].tolist();d['anchors']=np.flatnonzero(new[:,5]).tolist()
    b[:,0]=new[:,3];d['reference']=pred(b)
    data[key]=d
    options.append(f'<option value="{key}">{title} · 第 {start} 帧起</option>')
s=(o/'multiview.html').read_text(encoding='utf8')
s=s[:s.index('const data=')]+ 'const data=__DATA__'+s[s.index(", $=s=>document.getElementById"): ]
s=s[:s.index('<select id="clip"')]+'<select id="clip">'+''.join(options)+'''</select><select id="version"><option value="reference">时序参考帧</option><option value="frozen">原始 DINO 深度</option></select>'''+s[s.index('<button id="skeleton"'):]
s=s.replace('双路融合对照','时序参考帧').replace("(id>=12?12:id)+'.vmd   /   '+(id===11?'新舞蹈测试':'开发验证')","d.title").replace("(id>=12?12:id)+'.vmd   /   '+(id===11?'留出测试':'开发验证')","d.title")
s=s.replace("text('位置误差'","text('前后误差'").replace('d.dist[i].toFixed(2)','Math.abs(d.a[i][0]-d.b[i][0]).toFixed(2)')
s=s.replace("let vals=[...d.a,...d.b]","let vals=[...d.a,...d.b,...d.frozen.b,...d.reference.b]").replace(" for(let [s,col,dash] of [[d.a,ink", """ if(k===0&&$('version').value==='reference'){
    line(d.frozen.b.map((v,j)=>[X(j),Y(v[0])]),'#8057bd',2,[3,4])
    text('紫线 · 原始预测',x+141,y+27,15,'#8057bd',1)
    for(const j of d.anchors)dot(X(j),y+109,ink,3)
 }
 for(let [s,col,dash] of [[d.a,ink""").replace("text('粉色衬衫  /  固定相机'","text('青点 · 参考帧共 '+d.anchors.length+' 帧'")
(o/'reference.html').write_text(s.replace('__DATA__',json.dumps(data,allow_nan=False)),encoding='utf8')
js=Path('multiview.cjs').read_text().replace('multiview','reference').replace("'pose','hybrid','fusion','split'","'frozen','reference'").replace('[12,4800,11]',str(list(data)[1:]+[list(data)[0]]))
Path('reference.cjs').write_text(js)
