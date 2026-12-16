from pathlib import Path
p=Path('depthview.py')
s=p.read_text(encoding='utf8')
t=s[s.index("a=np.load('final11"):s.index('for d in data.values():\n x=')]
s=s.replace(t,t+t.replace('final11.npz','visnew.npz').replace('finalview','visview').replace('2160','5400').replace('2340','5580').replace("Path('.')/'final11.mp4'","o/'visual_input.mp4'"))
s=s[:s.index(' x=np.loadtxt(o/f"training/depth_')]+''' x=np.loadtxt(o/f"training/visual_{d['frame']}.csv",skiprows=1,delimiter=',')
 for col,key in enumerate(['depth','matched','visual'],2):
    b=np.array(d['split']['b'])
    b[:,0]=x[:,col]
    d[key]=dict(b=b.tolist(),err=d['split']['err'],dist=np.linalg.norm(b[:,:3]-np.array(d['a'])[:,:3],axis=1).tolist())
'''+s[s.index(" d.pop('hybrid'"):]
s=s.replace('<select id="clip"><option','<select id="clip"><option value="5400">11.vmd · 第 5400 帧起</option><option').replace('<option value="depth">独立深度分支','<option value="visual">骨骼 + DINO 深度</option><option value="matched">同期骨骼深度</option><option value="depth">上一版独立深度').replace('[2160,4500,5940]','[2160,4500,5940,5400]').replace('前后位移对照','DINO 深度对照').replace("o/'depth.html'","o/'visual_depth.html'").replace("'multiview','depth'","'multiview','visual_depth'").replace('"\'split\',\'depth\'"','"\'split\',\'depth\',\'matched\',\'visual\'"').replace('5940,4500,2160]','5940,4500,2160,5400]').replace("Path('depth.cjs')","Path('visual_depth.cjs')")
s=s.replace("(o/'visual_depth.html')",'''s=s.replace("let vals=[...d.a,...d.b]","let vals=[...d.a,...d.b,...d.matched.b]").replace(" for(let [s,col,dash] of [[d.a,ink", """ if(k===0&&$('version').value==='visual'){
    line(d.matched.b.map((v,j)=>[X(j),Y(v[0])]),'#8057bd',2,[3,4])
    text('紫线 · 同期骨骼',x+141,y+27,15,'#8057bd',1)
 }
 for(let [s,col,dash] of [[d.a,ink""")
(o/'visual_depth.html')''')
Path('visviewer.py').write_text(s,encoding='utf8')
