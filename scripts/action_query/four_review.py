import json,csv,sys
import numpy as np
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'artifacts/action_query/v3'
natural='--natural' in sys.argv
knee='--knee' in sys.argv
rolltest='--roll' in sys.argv
if rolltest:out=out.parent/'roll'
if natural:out=out.parent/'natural'
if knee:out=out.parent/'knee'
data={};tracks={};periodic={};context8={}
for key in ['red','portrait','full1','full2','black','real','korean']:
 pair=[]
 for mode in (('B','A') if rolltest else ('step','baseline','both','angle','control') if knee else ('new','old')):
  path=out/f'{key}_{mode}.csv'
  if mode=='baseline':path=out.parent/'natural'/f'{key}_new.csv'
  if natural and mode=='old':path=out.parent/'v3'/f'{key}_new.csv'
  with path.open() as f:
   reader=csv.reader(f)
   assert next(reader)==['center_sec','hip','squat','arm','bend']
   pair.append([[round(float(v),5) for v in row] for row in reader])
 assert all([r[0] for r in pair[0]]==[r[0] for r in other] for other in pair[1:])
 if knee:assert all(all((a[:2]+a[3:])==(b[:2]+b[3:]) for a,b in zip(pair[0],other)) for other in pair[1:])
 data[key]=pair
 if knee:
  latest=np.loadtxt(out.parent/'unified8'/f'{key}.csv',delimiter=',',skiprows=1)
  assert np.allclose(latest[:,0],np.arange(len(latest))/30,atol=1e-6)
  assert np.all((latest[:,1:]>=0)&(latest[:,1:]<=1))
  context8[key]=latest[:,1:4].round(5).tolist()
  gated=np.loadtxt(out.parent/'periodic'/f'{key}.csv',delimiter=',',skiprows=1)
  assert np.allclose(gated[:,0],np.array(pair[0])[:,0],atol=1e-5)
  periodic[key]=gated[:,1].round(5).tolist()
 track=out.parent/'natural'/f'{key}.json'
 if natural or track.exists():tracks[key]=json.loads(track.read_text())
root=Path(__file__).resolve().parents[2]
rotations={}
for key,stem in dict(red='wide',black='occlusion',full1='first',full2='second',korean='hip',real='v4_full').items():
 path=root/'outputs'/('vision191' if key=='real' else 'semantic_v4/real')/(stem+'.npz')
 with np.load(path) as src:
  a=src['axes'][:,[5,4,3]].astype(float)
 assert np.isfinite(a).all() and abs(len(a)/30-data[key][0][-1][0])<.7
 a[:,0]=np.unwrap(a[:,0],period=360)
 rotations[key]=a.round(3).tolist()
orientation=Path(__file__).with_name('orientation.js').read_text(encoding='utf8').replace('ORIENTATION_JSON',json.dumps(rotations))
if rolltest or knee:
 roll={}
 for key in data:
  a=np.loadtxt(out.parent/'roll'/f'{key}_roll.csv',delimiter=',',skiprows=1)
  assert np.allclose(a[:,0],np.array(data[key][0])[:,0],atol=1e-5)
  c=np.loadtxt(out.parent/'roll'/f'{key}_C.csv',delimiter=',',skiprows=1)
  assert np.allclose(a[:,0],c[:,0]) and np.isfinite(c).all()
  roll[key]={'B':a[:,1].round(3).tolist(),'C':c[:,1].round(3).tolist()}
  if knee:
   r=np.genfromtxt(out.parent/'roll_view'/f'{key}.csv',delimiter=',',names=True)
   assert np.allclose(a[:,0],r['center_sec'],atol=1e-5)
   for name in ('side','off','view','mix'):
    assert np.isfinite(r[name]).all()
    roll[key][name]=r[name].round(3).tolist()
 orientation='const queryRoll='+json.dumps(roll)+';\n'+orientation
 orientation=orientation.replace('deg[0]=',"""if(el('#rollsource').value!=='V4'){
  const series=queryRoll[src.value][el('#rollsource').value],k=Math.min(series.length-1,Math.max(0,(t*30-9.5)/10)),a=Math.floor(k);
  deg[2]=series[a]+(k-a)*(series[Math.min(a+1,series.length-1)]-series[a]);
 }
 deg[0]=""").replace('V4 朝向','V4 偏航和俯仰')
page="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>四动作 · 真人对照</title>
<style>
body{background:#10141c;color:#eee;font:14px system-ui;margin:8px auto;text-align:center}
main{position:relative;width:fit-content;margin:6px auto}video{display:block;max-height:72vh;max-width:98vw}
aside{position:absolute;top:5%;left:1%;pointer-events:none;display:flex;flex-direction:column;gap:3px}
.wide aside{flex-direction:row}
section{background:#0b0e18d9;padding:5px;border-radius:6px;color:var(--c);font:bold 12px monospace}
i{display:block;width:8px;height:7vh;background:#ffffff30;margin:4px auto;position:relative}
b,em{background:var(--c);position:absolute;bottom:0;left:0;right:0}
em{height:2px;left:-4px;right:-4px;background:white}
small{display:block;color:#ced5df;font-size:11px}
button,select,label{display:inline-block;background:#253043;color:#eee;border:none;border-radius:6px;padding:6px;margin:2px;cursor:pointer}
[hidden]{display:none!important}
#stamp{font:13px monospace}#note{margin:6px;color:#c3d0e0}
@media(max-height:650px){aside{flex-direction:row}section{padding:3px}}
aside{inset:0;display:block!important;overflow:hidden}
section{position:absolute;transform:translate(-50%,-50%);white-space:nowrap;line-height:1.2;border:1px solid #ffffff36;box-shadow:0 1px 5px #0004}
section i{height:clamp(20px,5vh,55px)}
section:nth-child(1),section:nth-child(4){padding:4px 6px;font-size:11px}
section:nth-child(1) i,section:nth-child(4) i{width:4.6em;height:6px;display:inline-block;vertical-align:middle;margin:0 6px}
section:nth-child(1) b,section:nth-child(4) b{height:100%;right:auto}
section:nth-child(1) small,section:nth-child(4) small{display:inline;margin-left:4px}
section:nth-child(1) em,section:nth-child(4) em{height:10px;width:2px;bottom:-3px}
section:nth-child(4){background:#10141ca8}
#stage{position:relative;width:fit-content;margin:6px auto}
#stage main{margin:0}
#stage:fullscreen,#stage.expanded{width:100%;height:100%;margin:0;display:grid;place-items:center;background:black}
#stage.expanded{position:fixed;inset:0;z-index:1000}
#stage:is(:fullscreen,.expanded) video{width:min(100vw,calc(100dvh * var(--ratio,1)));height:auto;max-height:100dvh;max-width:100vw}
#fs{position:absolute;top:6px;right:6px;background:#10141cdb;color:white;border:1px solid #ffffff50;z-index:2}
video::-webkit-media-controls-fullscreen-button{display:none}
main:hover output,main:focus-within output{bottom:min(65px,14%)!important}
</style>
<select id="src"><option value="red">RED · 横屏原片</option><option value="portrait">RED · 中心竖裁</option>
<option value="full1">全身 ① · 03:30–05:00</option><option value="full2">全身 ② · 07:35–09:00</option>
<option value="black">黑裙遮挡</option><option value="real">视觉</option><option value="korean">韩舞 · 正背面</option></select>
<select id="rate"><option>1</option><option>0.5</option><option>0.25</option></select> ×
<span id="stamp"></span>
<div id="stage"><main><video controls controlslist="nofullscreen" playsinline preload="auto"></video><aside></aside></main><button id="fs" title="全屏切换 (F)">全屏</button></div>
<div id="jump"></div><div id="toggles"></div>
<div id="note">彩色柱为四动作版，白线和下排数值为旧 D 组。每 20 帧估计一次窗口幅度，步幅 10 帧。</div>
<script>
const longScores=LONG_SCORES,periodic=PERIODIC,tracks=TRACKS,data=DATA, el=s=>document.querySelector(s), v=el('video'), src=el('#src'), rate=el('#rate');
function changeModel(){
 const latest=el('#model').value==='global4';
 el('#variant').hidden=latest;
 el('#gate').parentElement.hidden=latest;
 el('#note').textContent=latest?'彩色柱为统一 8 秒模型。白线和小字为旧版 20 帧模型，含双膝约束。扭胯未做两周期过滤。':'彩色柱为旧版，白线和小字为自然站姿版。顶部菜单切换下蹲方案。扭胯可开启两周期过滤。';
 draw();
}
const bars=['扭胯','下蹲','摆臂','弯腰'].map((name,i)=>{
 const color=['#58f1cd','#ffb362','#82c7ff','#f79ae0'][i],item=document.createElement('section');
 item.style.setProperty('--c',color);item.innerHTML=name+'<i><b></b><em></em></i><span></span><small></small>';el('aside').append(item);
 const label=document.createElement('label');label.style.color=color;label.innerHTML='<input type=checkbox checked>'+name;
 label.firstChild.onchange=e=>item.hidden=!e.target.checked;el('#toggles').append(label);return item;
});
/*ORIENTATION*/
function draw(){
 const rows=data[src.value][Number(el('#variant')?.value||0)],old=data[src.value][1], t=v.currentTime, idx=Math.max(0,Math.min(rows.length-1,Math.round((t*30-9.5)/10))),row=rows[idx];
 const latest=el('#model')?.value==='global4',frames=longScores[src.value];
 const current=latest?frames[Math.min(frames.length-1,Math.round(t*30))]:null;
 el('#stamp').textContent=t.toFixed(2)+'s · '+(latest?'8 秒 · 三动作统一预测':'中心 '+row[0].toFixed(2)+'s');
 const path=tracks[src.value],u=Math.max(0,6*t-.5),j=Math.floor(u);
 const point=k=>path[Math.min(path.length-1,k)];
 const [hx,hy,x,y,sx,sy,d,l]=path?point(j).map((a,i)=>a+(point(j+1)[i]-a)*(u-j)):[.5,.1,.5,.56,.5,.32,.28,.25];
 const W=v.clientWidth,H=v.clientHeight;
 drawAxes(t,W,H,x,y,l);
 const coords=[[hx,hy-.045],[x-d*1.1,y+.22*l],[sx+d*1.1,sy+.15*l],[(x+sx)/2,sy+(switches[0].checked?.27:.62)*(y-sy)]];
 bars.forEach((b,i)=>{
  const step=data[src.value][0][idx][i+1];
  const a=latest?current[i]:i===0&&el('#gate')?.checked?periodic[src.value][idx]:row[i+1],o=latest?step:old[idx][i+1],horizontal=i===0||i===3;
  b.querySelector('b').style[horizontal?'width':'height']=100*a+'%';
  b.querySelector('em').style[horizontal?'left':'bottom']=100*o+'%';
  b.querySelector('span').textContent=a.toFixed(2);b.lastChild.textContent=o.toFixed(2);
  const dx=b.offsetWidth/2+4,dy=b.offsetHeight/2+4;
  b.style.left=Math.max(dx,Math.min(W-dx,coords[i][0]*W))+'px';
  b.style.top=Math.max(dy,Math.min(H-dy-Math.min(55,H*.12),coords[i][1]*H))+'px';
 });
}
let pending=0;
function load(at){
 pending=at;
 v.src=(src.value==='portrait'?'../v3/':'../v2/')+src.value+'.mp4';v.playbackRate=+rate.value;el('#jump').replaceChildren();
 el('main').classList.toggle('wide',['red','black'].includes(src.value));
 const stops={real:[0,2,12.8,13,17.57],korean:[0,6,11,16,20,25,30],full1:[0,15,30,45,60,75],full2:[0,15,30,45,60,75],black:[0,45,90,135,180,225,270]};
 if(!stops[src.value]){
  const toggle=document.createElement('button');toggle.textContent=src.value==='red'?'同时间竖裁':'同时间横屏';
  toggle.onclick=()=>{const t=v.currentTime;src.value=src.value==='red'?'portrait':'red';load(t)};el('#jump').append(toggle);
 }
 for(const t of stops[src.value]||[0,23,25.65,26,29.03,32,34,35,60,90,120]){
 const b=document.createElement('button');b.textContent=t+' s';b.onclick=()=>{v.pause();v.currentTime=t;draw()};el('#jump').append(b)}
}
rate.onchange=()=>v.playbackRate=+rate.value;src.onchange=()=>load(0);v.onseeked=draw;
const stage=el('#stage'),fs=el('#fs');
function syncScreen(){
 fs.textContent=document.fullscreenElement===stage||stage.classList.contains('expanded')?'退出全屏':'全屏';
 requestAnimationFrame(draw);
}
async function toggleScreen(){
 if(stage.classList.contains('expanded'))stage.classList.remove('expanded');
 else if(document.fullscreenElement)await document.exitFullscreen();
 else try{await stage.requestFullscreen()}catch{stage.classList.add('expanded')}
 syncScreen();
}
fs.onclick=toggleScreen;
document.addEventListener('fullscreenchange',syncScreen);
v.addEventListener('dblclick',e=>{e.preventDefault();toggleScreen()});
document.addEventListener('keydown',e=>{
 if(e.repeat||e.ctrlKey||e.altKey||e.metaKey)return;
 if(e.key==='Escape'&&stage.classList.contains('expanded'))toggleScreen();
 if(e.code==='KeyF'){e.preventDefault();toggleScreen()}
},true);
v.onloadedmetadata=()=>{stage.style.setProperty('--ratio',v.videoWidth/v.videoHeight);v.playbackRate=+rate.value;v.currentTime=pending;draw()};load(29.03);
if(el('#model'))changeModel();
new ResizeObserver(draw).observe(v);el('#toggles').addEventListener('change',draw);
function tick(){if(!v.paused)draw();requestAnimationFrame(tick)}tick();
</script>"""
if natural:page=page.replace('四动作版','自然站姿版').replace('旧 D 组','上一轮四动作版')
if rolltest:
 page=page.replace('<div id="jump">','<label>侧倾黄线 <select id="rollsource" onchange="draw()"><option value="C">C · 独立空间查询</option><option value="B">B · 联合查询</option><option value="V4">V4 · 旧版</option></select></label><div id="jump">')
 page=page.replace('彩色柱为四动作版，白线和下排数值为旧 D 组','彩色柱为 B 组（五查询），白线和小字为 A 组（四查询）。两组均未过滤扭胯')
 page=page.replace('full2:[0,15,30','full2:[0,15,19.98,20.32,21,30')
if knee:
 page=page.replace('<select id="rate">','<select id="variant" onchange="draw()"><option value="0">双膝约束＋抬脚样本</option><option value="2">双膝约束</option><option value="3">仅调权重</option><option value="4">原评分重练</option></select><select id="rate">')
 page=page.replace('彩色柱为四动作版，白线和下排数值为旧 D 组','彩色柱为所选方案，白线和小字为自然站姿版。仅下蹲输出有变化')
 page=page.replace('full2:[0,15,30','full2:[0,15,19.98,20.32,21,30').replace('load(29.03);',"src.value='full2';load(20.32);")
 page=page.replace('<div id="jump">','<label style="color:#58f1cd"><input type="checkbox" id="gate" checked onchange="draw()">扭胯须连续两周期</label><div id="jump">').replace('仅下蹲输出有变化','扭胯白线为过滤前幅度，下拉菜单只切换下蹲方案')
 page=page.replace('<div id="jump">','<label>黄线侧倾 <select id="rollsource" onchange="draw()"><option value="mix">近景＋侧向加权</option><option value="V4">V4 · 截图原版</option><option value="C">C · 未加权</option><option value="off">非正面加权</option><option value="side">侧向加权</option><option value="view">近景训练</option></select></label><div id="jump">')
 page=page.replace('17.57],korean:[0,6,11','17.57,40.4],korean:[0,6.13,11').replace('下拉菜单只切换下蹲方案','顶部菜单切换下蹲方案，黄线菜单只切换侧倾')
 page=page.replace('<select id="variant"','<select id="model" onchange="changeModel()"><option value="global4">统一 8 秒模型</option><option value="legacy">旧版 · 20 帧</option></select><select id="variant"')
 page=page.replace(",'弯腰'",'').replace('四动作','三动作').replace('29.03,32','29.03,29.32,32')
 page=page.replace('6.13,11,16,20,25','6.13,11,13,16,20,22,25')
if knee:
 page=page.replace('<select id="src">','<a style="color:#58f1cd" href="real_review.html">原生播放</a> <select id="src">')
(out/('overlay_debug.html' if knee else 'real_review.html')).write_text(page.replace('LONG_SCORES',json.dumps(context8,allow_nan=False)).replace('PERIODIC',json.dumps(periodic)).replace('TRACKS',json.dumps(tracks)).replace('DATA',json.dumps(data,allow_nan=False)).replace('/*ORIENTATION*/',orientation),encoding='utf8')
if knee:
 if not all((out/version/f'{key}.mp4').is_file() for version in ('native_roll8',) for key in data if key not in ('red','black')):
  raise RuntimeError('Run native_review.py --roll8 to generate all native MP4s first')
 for entry in ['real_review.html','interactive.html']:
  (out/entry).write_bytes(Path(__file__).with_name('native_review.html').read_bytes())
