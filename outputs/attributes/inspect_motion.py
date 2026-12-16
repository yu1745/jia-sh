"""Build a standalone attribute viewer. XYZ for drawing lives only in this preview."""
from extract import *
clips=[]
for k,frame,label in [(3,6236,'俯身'),(8,1712,'屈膝'),(7,2150,'转身'),(6,6409,'抬臂')]:
    with np.load(CACHE/f'{k}.npz') as a:
        i=np.searchsorted(a['frame'],frame)
        s=slice(i-90,i+90)
        t=a['frame'][s]
        assert np.all(np.diff(t)==1)
        j=np.memmap(W/f'scale10k/{k}.bin','f','r').reshape(-1,17,3)[t]
        j-=j[:,11:13].mean(1,keepdims=True)
        def val(key):
            h=list(a['names']).index(key)
            return np.where(a['valid'][s,h],a['state'][s,h],np.nan)
        def circ(key): return np.arctan2(val(key+'_sin'),val(key+'_cos'))
        v=np.degrees(np.column_stack([val('bend'),val('lean_left'),circ('twist'),val('waist_pitch'),
            circ('waist_roll'),circ('waist_yaw'),val('left_elbow'),val('right_elbow'),
            val('left_knee'),val('right_knee'),val('leg_spread'),circ('hip_heading'),circ('shoulder_heading')]))
        clips.append(dict(k=k,title=label,start=int(t[0]),pos=np.rint(j*1000).astype(int).tolist(),
            v=[[int(round(x)) if np.isfinite(x) else None for x in row] for row in v]))
html="""<!doctype html><meta charset="UTF-8"><title>动作属性回放</title>
<style>
*{box-sizing:border-box}body{background:#101a2b;color:#ecf4ff;font:16px system-ui;margin:4vh auto;padding:0 20px;max-width:1120px}
header,footer{display:flex;gap:12px;align-items:center;flex-wrap:wrap}h2{font-size:24px;margin:12px auto 12px 0}
button{border:none;background:#293b53;color:inherit;padding:9px 18px;font:inherit;border-radius:8px;cursor:pointer}
.on{background:#66dfc3;color:#0b2731}section{display:grid;grid-template-columns:1.55fr 1fr;gap:30px;margin:22px 0}
canvas{width:100%;margin:auto;background:#16253a;border-radius:16px}
.row{display:grid;grid-template-columns:96px 1fr 54px;gap:10px;align-items:center;height:36px;font-size:15px}
.row:nth-child(4),.row:nth-child(7),.row:nth-child(12){margin-top:10px;border-top:1px solid #2c405b}
b{text-align:right;font-variant-numeric:tabular-nums}i{height:6px;border-radius:6px;background:#30445c;position:relative}em{position:absolute;height:100%;border-radius:8px}
input{flex:1;accent-color:#66dfc3}p,span{color:#afc2d7;font-size:14px}
@media(max-width:760px){section{display:block}h2{width:100%}button{padding:7px 10px}}
</style>
<header><h2>动作属性回放</h2></header>
<section><canvas width=900 height=820></canvas><div id=bars></div></section>
<footer><button id=play class=on>播放</button><input id=seek type=range min=0 max=179 value=90><span id=stamp></span></footer>
<p>画面以髋部为中心。绿色为舞者左侧，橙色为右侧。腰部角度相对骨盆，髋向与肩向相对正视观察者。数值为角度，跨越 ±180° 时训练数据使用正弦和余弦。</p>
<script>
const data=DATA, labels='躯干前倾 躯干左倾 肩胯扭转 腰部俯仰 腰部侧滚 腰部偏航 左肘弯曲 右肘弯曲 左膝弯曲 右膝弯曲 双腿夹角 髋向 肩向'.split(' ')
const c=document.querySelector('canvas').getContext('2d')
let clip=0,f=90,running=false,last=0
let rows=labels.map(l=>{let r=document.createElement('div');r.className='row';r.innerHTML=l+'<i><em></em></i><b></b>';bars.append(r);return r})
let buttons=data.map((o,i)=>{let b=document.createElement('button');b.textContent=o.title;b.onclick=()=>{clip=i;f=90;draw()};document.querySelector('header').append(b);return b})
function draw(){
 let a=data[clip],p=a.pos[f]
 buttons.forEach((b,i)=>b.className=i===clip?'on':'')
 seek.value=f;stamp.textContent='VMD '+a.k+'  ·  帧 '+(a.start+f)+'  ·  '+(f/30).toFixed(2)+' s'
 c.clearRect(0,0,900,820)
 for(let s=0;s<2;s++){
  c.save();c.beginPath();c.rect(s*450,0,450,820);c.clip()
  c.textAlign='center';c.fillStyle='#cedef3';c.font='24px system-ui';c.fillText(s?'侧视':'正视',225+s*450,65)
  let point=i=>[225+s*450+p[i][s*2]*.315,436-p[i][1]*.315]
  function line(a,b,color,w){c.strokeStyle=color;c.lineWidth=w;c.lineCap='round';c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke()}
  line([225+450*s,110],[225+450*s,760],'#324861',2)
  line([30+450*s,436],[420+450*s,436],'#324861',2)
  for(let [i,j] of [[5,6],[11,12],[5,11],[6,12],[3,4],[4,11],[4,12],[0,3]])line(point(i),point(j),'#b2c5e0',10)
  line(point(0),point(0),'#e1e9fa',53)
  for(let side of [0,1].sort((a,b)=>p[5+b][s?0:2]-p[5+a][s?0:2])){
   let color=side?'#ffb968':'#66dfc3'
   for(let i of [5,7,11,13])line(point(i+side),point(i+2+side),color,14)
   for(let i of [1,5,7,9,11,13,15])line(point(i+side),point(i+side),color,i===1?10:21)
  }
  c.restore()
 }
 rows.forEach((r,i)=>{let x=a.v[f][i],b=r.querySelector('em'),one=i>=6&&i<=10
 let w=Math.min(1,Math.abs(x)/180)*(one?100:50)
 b.style.width=w+'%';b.style.left=(one?0:x<0?50-w:50)+'%';b.style.background=x<0?'#ffb968':'#66dfc3';r.lastChild.textContent=x==null?'—':x+'°'})
}
play.onclick=()=>{running=!running;last=performance.now();play.textContent=running?'暂停':'播放'}
seek.oninput=()=>{f=Number(seek.value);draw()}
function tick(t){if(running&&t-last>=1000/30){let n=Math.floor((t-last)*.03);last+=n/.03;f=(f+n)%180;draw()}requestAnimationFrame(tick)}
draw();requestAnimationFrame(tick)
</script>"""
(HERE/'motion.html').write_text(html.replace('DATA',json.dumps(clips,ensure_ascii=False)),encoding='utf-8')
