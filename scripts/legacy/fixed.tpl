<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>六轴预测回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#ecf1f6;color:#152e43;font:15px "Microsoft YaHei",sans-serif}main{max-width:1600px;margin:auto}canvas{width:100%;display:block}footer{display:flex;align-items:center;gap:10px;padding:12px 2%;flex-wrap:wrap}select,button{background:white;border:1px solid #cfdbe6;border-radius:7px;padding:9px 14px;font:inherit;cursor:pointer;color:inherit}button:hover{background:#e2eefb}#play{background:#1758bc;color:white}input{flex:1;min-width:100px}output{font:15px Consolas}
</style><main><canvas id="view" width="1600" height="960"></canvas><footer><select id="clip"><option value="12">12.vmd · 第 1720 帧起</option><option value="420">12.vmd · 第 420 帧起</option><option value="3330">12.vmd · 第 3330 帧起</option><option value="6780">12.vmd · 第 6780 帧起</option><option value="1">1.vmd · 训练</option><option value="3">3.vmd · 训练</option></select><select id="version"><option value="new">修正模型 + DINO</option><option value="pose">修正模型 · 关闭 DINO</option><option value="old">原始模型</option></select><button id="prev">上一帧</button><button id="play">暂停</button><button id="next">下一帧</button><input id="seek" type="range" min="0" max="179" value="0"><output id="time"></output><select id="speed"><option value=".25">0.25×</option><option value=".5">0.5×</option><option value="1" selected>1×</option></select></footer></main>
<script>
const data=__DATA__, $=s=>document.getElementById(s),c=$('view').getContext('2d')
const navy='#152e43',gray='#5a7087',ink='#006d88',orange='#d6511c',light='#e0e8ef'
function text(str,x,y,size=19,color=navy,bold=0,align='left'){
 c.font=(bold?'600 ':'')+size+'px "Microsoft YaHei",sans-serif';c.fillStyle=color;c.textAlign=align;c.fillText(str,x,y)
}
function box(x,y,w,h,fill='#fff',r=14){c.fillStyle=fill;c.beginPath();c.roundRect(x,y,w,h,r);c.fill()}
function line(ps,color,width=2,dash=[]){
 c.beginPath();ps.forEach(([x,y],j)=>j?c.lineTo(x,y):c.moveTo(x,y));c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([])
}
function dot(x,y,col,r=5){c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.fillStyle=col;c.fill()}
let d,id,ims,i=0,t=0,last=0,playing=false,az=-.42
const add=(a,b)=>a.map((v,k)=>v+b[k]),mul=(a,n)=>a.map(v=>v*n)
function basis(v){
 let [r,p,y]=v.slice(3).map(k=>k*Math.PI/180),C=Math.cos,S=Math.sin
 return [[C(y)*C(p),S(y)*C(p),-S(p)],[C(y)*S(p)*S(r)-S(y)*C(r),S(y)*S(p)*S(r)+C(y)*C(r),C(p)*S(r)],[C(y)*S(p)*C(r)+S(y)*S(r),S(y)*S(p)*C(r)-C(y)*S(r),C(p)*C(r)]]
}
function axes(){
 const proj=([x,y,z])=>[Math.sin(az)*x+Math.cos(az)*y,.55*(Math.cos(az)*x-Math.sin(az)*y)-.835*z]
 const all=[...d.a,...d.b].map(proj),xx=all.map(p=>p[0]),yy=all.map(p=>p[1])
 const extent=a=>Math.max(...a)-Math.min(...a),mid=a=>(Math.max(...a)+Math.min(...a))/2
 const scale=Math.min(325/extent(xx),390/extent(yy),100)
 const screen=p=>add([667-mid(xx)*scale,458-mid(yy)*scale],mul(proj(p),scale))
 c.save();c.beginPath();c.rect(418,174,496,576);c.clip()
 for(let n=-36;n<=36;n+=1){
  line([screen([n,-40,0]),screen([n,40,0])],'#e8eef3',1.3)
  line([screen([-40,n,0]),screen([40,n,0])],'#e8eef3',1.3)
 }
 const origin=screen([0,0,0]);dot(...origin,gray,4);text('起点',origin[0],origin[1]+24,16,gray)
 const a=screen(d.a[i]),b=screen(d.b[i]);line([a,b],'#8d9aad',2,[3,5])
 for(let [series,col,dash] of [[d.a,ink,[]],[d.b,orange,[8,5]]]){
  line(series.slice(0,i+1).map(screen),col,3,dash)
  const v=series[i],o=screen(v)
  basis(v).forEach((dir,k)=>{
    let w=proj(dir),e=add(o,mul(w,64)),u=Math.atan2(w[1],w[0])
    line([o,e],col,4,dash)
    line([add(e,[-11*Math.cos(u-.52),-11*Math.sin(u-.52)]),e,add(e,[-11*Math.cos(u+.52),-11*Math.sin(u+.52)])],col,4)
    let label=add(o,mul(w,col===ink?82:104));text('XYZ'[k],label[0],label[1]+6,17,col,1,'center')
  })
  dot(...o,col,7);dot(...o,'white',3)
 }
 c.restore()
}
const titles=['X  前后','Y  左右','Z  上下','Roll  侧倾','Pitch  俯仰','Yaw  偏航']
function plot(k){
 let x=942,y=112+k*127,w=626
 box(x,y,w,117)
 text(titles[k],x+17,y+27,18,navy,1)
 let fmt=v=>v.toFixed(k<3?2:1)+(k<3?'':'°')
 text(fmt(d.a[i][k]),x+w-147,y+27,19,ink,1,'right');text(fmt(d.b[i][k]),x+w-22,y+27,19,orange,1,'right')
 let vals=[...d.a,...d.b].map(z=>z[k]),lo=Math.min(...vals),hi=Math.max(...vals),X=j=>x+83+(w-105)*j/179,Y=v=>y+100-56*(v-lo)/(hi-lo||1)
 for(let v of [hi,lo]){text(v.toFixed(1),x+70,Y(v)+5,15,gray,0,'right');line([[X(0),Y(v)],[X(179),Y(v)]],light,1)}
 if(lo<0&&hi>0)line([[X(0),Y(0)],[X(179),Y(0)]],'#c4d2df',1,[3,4])
 line([[X(i),y+36],[X(i),y+106]],'#708599',1.5)
 for(let [s,col,dash] of [[d.a,ink,[]],[d.b,orange,[8,4]]]){
  line(s.map((v,j)=>[X(j),Y(v[k])]),col,2.7,dash);dot(X(i),Y(s[i][k]),col,5)
 }
}
function draw(f){
 i=Math.min(179,Math.max(0,Math.floor(f)))
 box(0,0,1600,960,'#ecf1f6',0)
 text('六轴修正对照',32,60,35,navy,1)
 text((id>=12?12:id)+'.vmd   /   '+(id>=12?'留出验证':'训练片段')+'   /   第 '+(d.frame+i)+' 帧',297,58,21,gray)
 for(const [x,col,dash,title] of [[975,ink,[],'VMD 原始标签'],[1267,orange,[9,5],''+$('version').selectedOptions[0].textContent+'']]){
  line([[x,50],[x+54,50]],col,4,dash);text(title,x+66,57,21,col,1)
 }
 box(32,112,366,645);box(414,112,510,645)
 text('模型输入',55,154,23,navy,1);text('224 × 224',375,154,17,gray,0,'right')
 text('三维轨迹与朝向',437,154,23,navy,1);text('ROS 坐标系',899,154,17,gray,0,'right')
 c.drawImage(ims[i],45,230,340,340)
 text('粉色衬衫  /  固定相机',215,619,19,gray,0,'center')
 text($('version').value==='pose'?'仅模拟二维关节':'RGB + 模拟二维关节',215,653,19,gray,0,'center')
 axes()
 box(32,773,434,91);box(480,773,444,91)
 text('位置误差',53,827,21,gray);text(d.dist[i].toFixed(2)+' MMD',441,831,31,navy,1,'right')
 text('旋转误差',503,827,21,gray);text(d.err[i].toFixed(1)+'°',896,831,31,navy,1,'right')
 for(let j=0;j<6;j++)plot(j)
 text('仅对齐首帧位置　·　固定相机　·　未归一化、未回中',34,925,19,gray)
 let a=950,b=1562;line([[a,917],[b,917]],'#cbd8e4',5);line([[a,917],[a+(b-a)*i/179,917]],ink,5);dot(a+(b-a)*i/179,917,ink,7)
 text((i/30).toFixed(2)+' s  /  6.00 s',922,924,18,navy,1,'right')
 $('time').textContent=(i/30).toFixed(2)+' / 6.00 s';$('seek').value=i
}
function play(on){playing=on;last=performance.now();$('play').textContent=on?'暂停':'播放'}
function seek(f){play(false);draw(f);t=i}
let gen=0
async function load(){
 let token=++gen;play(false);let key=+$('clip').value,imgs=data[key].images.map(b=>{let im=new Image();im.src='data:image/jpeg;base64,'+b;return im})
 await Promise.all(imgs.map(x=>x.decode()));if(token!==gen)return
 id=key;ims=imgs;t=0;swap();draw(0);window.ready=true;play(!matchMedia('(prefers-reduced-motion: reduce)').matches)
}
function swap(){
 const x=data[id];d=$('version').value==='new'?x:$('version').value==='pose'?{...x,b:x.pose,dist:x.posedist,err:x.poseerr}:{...x,b:x.old,dist:x.olddist,err:x.olderr}
 draw(i)
}
$('version').onchange=swap;$('clip').onchange=load;$('play').onclick=()=>play(!playing);$('seek').oninput=e=>seek(+e.target.value)
$('prev').onclick=()=>seek(i-1);$('next').onclick=()=>seek(i+1)
document.onkeydown=e=>{if(e.target.tagName==='SELECT')return;let a={Space:'play',ArrowLeft:'prev',ArrowRight:'next'}[e.code];if(a){e.preventDefault();$(a).click()}}
$('view').onpointerdown=e=>{const r=e.target.getBoundingClientRect(),x=(e.clientX-r.left)*1600/r.width;if(x>1025)seek(Math.round((x-1025)/521*179))}
function tick(now){if(playing){t=(t+Math.max(0,now-last)*.03*Number($('speed').value))%180;if(i!==Math.floor(t))draw(t)}last=now;requestAnimationFrame(tick)}
load();requestAnimationFrame(tick)
</script>
