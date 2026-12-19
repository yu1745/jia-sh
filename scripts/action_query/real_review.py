"""Build a local viewer next to real.mp4 and korean.mp4 with embedded CSV scores."""
import csv,json
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'artifacts/action_query/v2'
data={}
for key in ('real','korean','full1','full2','black','red','real_mask','real_zoom'):
    with (out/(key+'.csv')).open() as f:
        reader=csv.reader(f)
        assert next(reader)==['center_sec','hip','squat','arm','bend','chest']
        data[key]=[list(map(float,row)) for row in reader]
html="""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
<title>D · 真人动作复核</title>
<style>
body{background:#10141c;color:#eee;font:14px system-ui;margin:10px auto;text-align:center}
main{position:relative;width:fit-content;margin:8px auto}video{display:block;max-height:73vh;max-width:98vw}
aside{position:absolute;top:7%;left:1%;pointer-events:none;display:flex;flex-direction:column;gap:4px}
main.wide aside{top:3%;flex-direction:row}
main.wide i{height:min(7vh,10vw)}
@media(max-height:600px){aside{flex-direction:row;gap:1px}section{padding:2px!important}}
#info{color:#b4cbe0;font-size:12px;margin:6px}
section{background:#0b0e18ca;padding:5px;border-radius:6px;color:var(--c);font:bold 12px monospace}
i{display:block;width:6px;height:7vh;background:#ffffff30;margin:3px auto;position:relative}
b{background:var(--c);position:absolute;bottom:0;left:0;right:0}
button,select,label{display:inline-block;background:#253043;color:#eee;border:none;border-radius:6px;padding:6px;margin:2px;cursor:pointer}
small{color:#acb9ce}#stamp{font:13px monospace}
</style>
<select id="src"><option value="real">视觉 · 191 秒</option><option value="korean">韩舞 · 正背面</option>
<option value="full1">全身 ① · 03:30–05:00</option>
<option value="full2">全身 ② · 07:35–09:00</option>
<option value="black">黑裙遮挡 · 296 秒</option>
<option value="red">横版 RED · 124 秒</option>
<option value="real_mask">全身 ① · 下方遮挡对照</option>
<option value="real_zoom">全身 ① · 近景对照</option></select>
<select id="rate"><option>1</option><option>0.5</option><option>0.25</option></select> ×
<span id="stamp"></span>
<main><video controls playsinline preload="auto"></video><aside></aside></main>
<div id="jump"></div><div id="compare"></div><div id="toggles"></div><div id="info"></div>
<small>D · 1200 步　每 20 帧估计整段幅度，取最近窗口，无平滑。数值为幅度，非概率。</small>
<script>
const data=DATA, el=s=>document.querySelector(s), v=el('video'), src=el('#src'), rate=el('#rate');
const bars=['扭胯','下蹲','摆臂','弯腰','胸椎后伸'].map((name,i)=>{
 const color=['#58f1cd','#ffb362','#82c7ff','#f79ae0','#ffed73'][i],item=document.createElement('section');
 item.style.setProperty('--c',color);item.innerHTML=name+'<i><b></b></i><span></span>';el('aside').append(item);
 const label=document.createElement('label');label.style.color=color;label.innerHTML='<input type=checkbox checked>'+name;
 label.firstChild.onchange=e=>item.hidden=!e.target.checked;el('#toggles').append(label);return item;
});
function draw(){
 const rows=data[src.value], t=v.currentTime, row=rows[Math.max(0,Math.min(rows.length-1,Math.round((t*30-9.5)/10)))];
 el('#stamp').textContent=t.toFixed(2)+'s · 窗口中心 '+row[0].toFixed(2)+'s';
 bars.forEach((b,i)=>{const a=row[i+1];b.querySelector('b').style.height=Math.min(100,100*a)+'%';b.lastChild.textContent=a.toFixed(2)});
}
let pending=0;
function load(at=0){
 pending=at;
 v.src=src.value+'.mp4';v.playbackRate=+rate.value;el('#jump').replaceChildren();
 const wide=['black','red'].includes(src.value);
 el('main').classList.toggle('wide',wide);
 el('#info').textContent=(wide?'横屏原片 · 推理时上下补边 · ':'竖屏原片 · ')+data[src.value].length+' 个窗口';
 const stops={real:[0,2,12.8,13,17.57],korean:[0,6,11,16,20,25,30],full1:[0,15,30,45,60,75],full2:[0,15,30,45,60,75],black:[0,45,90,135,180,225,270],red:[0,20,40,60,80,100,120]};
 el('#compare').replaceChildren();
 if(['full1','real_mask','real_zoom'].includes(src.value)){
  el('#compare').append('同步对照 · 前 30 秒 ');
  for(const [key,name] of [['full1','原片'],['real_mask','遮腿'],['real_zoom','近景']]){
   const btn=document.createElement('button');btn.textContent=name;btn.disabled=src.value===key;
   btn.onclick=()=>{const t=v.currentTime;src.value=key;load(t>=30?0:t)};el('#compare').append(btn);
  }
 }
 for(const t of stops[src.value]||[0,5,10,15,20,25]){
 const b=document.createElement('button');b.textContent=t+' s';b.onclick=()=>{v.pause();v.currentTime=t;draw()};el('#jump').append(b)}
 draw()
}
rate.onchange=()=>v.playbackRate=+rate.value;src.onchange=()=>load();v.onseeked=draw;
v.onloadedmetadata=()=>{v.playbackRate=+rate.value;v.currentTime=pending;draw()};load();
function tick(){if(!v.paused)draw();requestAnimationFrame(tick)}tick();
</script>"""
(out/'real_review.html').write_text(html.replace('DATA',json.dumps(data,allow_nan=False)),encoding='utf8')
