import json,numpy as np
from pathlib import Path
o=Path('../outputs')
a=np.loadtxt(o/'training/mv_auto2450.csv',delimiter=',',skiprows=1)
b=np.loadtxt(o/'split11.csv',delimiter=',',skiprows=1)
print(abs(a[:,19:22]-b[:,2:5]).max(),abs((a[:,16:19]-b[:,5:8]+180)%360-180).max())
db=json.loads(Path('multiview.json').read_text())
data={11:db['auto2450'],12:db['auto1720'],4800:db['auto4800']}
for d in data.values():
 h,f=d['hybrid'],d['fusion']
 d['split']=dict(b=[x[:3]+y[3:] for x,y in zip(h['b'],f['b'])],dist=h['dist'],err=f['err'])
s=(o/'rtmpose.html').read_text(encoding='utf8')
s=s[:s.index('const data=')]+ 'const data=__DATA__'+s[s.index(", $=s=>document.getElementById"): ]
s=s[:s.index('<select id="clip"')]+'''<select id="clip"><option value="11">11.vmd · 第 2450 帧起</option><option value="12">12.vmd · 第 1720 帧起</option><option value="4800">12.vmd · 第 4800 帧起</option></select><select id="version"><option value="split">旧版位移 + 双路旋转</option><option value="fusion">RTMPose + DINO</option><option value="pose">仅 RTMPose</option><option value="hybrid">旧版集成</option></select>'''+s[s.index('<button id="skeleton"'):]
s=s.replace('RTMPose 对照','双路融合对照').replace("id>=12?'留出验证':'训练片段'","id===11?'留出测试':'开发验证'").replace("$('version').value==='full'?'YOLOX 自动人体框':'渲染器提供裁剪框'","'YOLOX 自动人体框'")
s=s[:s.index('id=key;normal=imgs;')]+'''id=key;ims=imgs;t=0;swap();draw(0);window.ready=true;play(!matchMedia('(prefers-reduced-motion: reduce)').matches)
}
$('skeleton').onclick=()=>{$('skeleton').textContent=$('skeleton').textContent==='隐藏关节'?'显示关节':'隐藏关节';draw(i)}
function swap(){const x=data[id];d={...x,...x[$('version').value]};draw(i)}
'''+s[s.index("$('version').onchange"):]
(o/'multiview.html').write_text(s.replace('__DATA__',json.dumps(data)),encoding='utf8')
js=Path('fixed.cjs').read_text().replace('fixed','multiview')
js=js[:js.index("await p.selectOption('#version'")]+"""for(const m of ['pose','hybrid','fusion','split'])await p.selectOption('#version',m)
"""+js[js.index('for(let id of'):].replace('[420,3330,6780,1,3,12]','[12,4800,11]')
Path('multiview.cjs').write_text(js)
