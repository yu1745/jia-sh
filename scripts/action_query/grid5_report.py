"""Small offline comparison page with synchronized frame values around black 1:19."""
from pathlib import Path
import numpy as np
import json
save=Path(__file__).resolve().parents[2]/'artifacts/action_query/grid5'
def read(name):return json.loads((save/name).read_text('utf8'))
def pct(x):return f'{x*100:.1f}%'
def fmt(k,x):return f'{x:.2f}°' if k not in ('arm','squat') else f'{x:.3f}'
def report():
    comp=read('comparison.json');test=read('test.json')
    names={'pitch':'骨盆俯仰','yaw':'偏航','roll':'侧倾','squat':'下蹲','arm':'摆臂'}
    lines=[]
    for group,label in [('dance','常规舞蹈'),('study','专项动作')]:
        c=comp[group]
        lines.append('<section><h2>'+label+' <small>同画面对照 · 32 段</small></h2>')
        lines.append('<table><thead><tr><th>平均绝对误差</th><th>上一版</th><th>新版</th><th>降幅</th></tr></thead><tbody>')
        for k,name in names.items():
            a=c['old'][k]['mae'];b=c['new'][k]['mae']
            lines.append(f'<tr><td>{name}</td><td>{fmt(k,a)}</td><td>{fmt(k,b)}</td><td>{pct(1-b/a)}</td></tr>')
        a,b=[c[tag]['squat'] for tag in ('old','new')]
        lines.append(f'</tbody></table><p>下蹲阈值为 0.5，精确率由 {pct(a["precision"])} 变为 {pct(b["precision"])}，召回率由 {pct(a["recall"])} 变为 {pct(b["recall"])}。</p></section>')
    study=test['study']
    pitchlines=[]
    for key,label in [('dance','常规舞蹈'),('study','专项合计'),('isolate','独立翻胯'),('drive','送胯与后翘'),('circle','绕胯'),('low','下蹲组合'),('combo','侧倾组合'),('bow','弯腰对照')]:
        d=test[key]
        a=d['base_pitch'];b=d['pitch']
        acc=(f'{b["direction_pct"]:.1f}%' if 'direction_pct' in b else '—')
        pitchlines.append(f'<tr><td>{label} · {d["windows"]}</td><td>{a["mae"]:.2f}°</td><td>{b["mae"]:.2f}°</td><td>{acc}</td></tr>')
    load=lambda k:np.loadtxt(save/'real'/(k+'.csv'),skiprows=1,delimiter=',')[77*30:82*30+1]
    normal,portrait=load('black'),load('black_portrait')
    samples=np.column_stack([normal[:,0],normal[:,7],normal[:,1],portrait[:,1],normal[:,8],normal[:,2],portrait[:,2]])
    doc="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>五项独立预测 · 测试结果</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0e131c;color:#e5edf8;font:15px/1.65 system-ui;font-variant-numeric:tabular-nums}
main{width:min(96%,1020px);margin:24px auto 64px;padding:0 12px}
h1,h2{margin:0 0 8px;line-height:1.35;letter-spacing:-.02em}h1{font-size:clamp(23px,3vw,34px)}h2{font-size:19px;margin-top:22px}
p,small,summary{color:#afbed3;font-weight:400}small,p{font-size:14px}p{margin:6px 0 14px}
a{color:#7de3ff;text-underline-offset:4px}nav,.line{display:flex;flex-wrap:wrap;gap:12px;align-items:center}
nav{justify-content:space-between;margin-bottom:24px;border-bottom:1px solid #35445a;padding-bottom:14px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:26px}
table{width:100%;border-collapse:collapse;font-size:14px}tr{border-bottom:1px solid #293648}td,th{padding:9px 5px;text-align:right}
th{font-size:13px;font-weight:500;color:#afbed3;background:#182231}td:first-child,th:first-child{text-align:left}
td:nth-child(3){color:#5be6cf;font-weight:700}strong{color:#f4c778}
canvas{display:block;width:100%;height:218px;background:#111b29;border-radius:6px;touch-action:pan-y}
button{color:#d8e6fa;background:#172335;border:1px solid #35445a;padding:6px 12px;font:inherit;border-radius:6px;cursor:pointer}
button[aria-pressed=true]{color:#10202a;background:#83e5e3;border-color:transparent}
#values{gap:18px;font-size:14px;padding:8px 0}#values span{font-weight:600}#time{font-weight:700}
.line a{margin-left:auto}.line a+a{margin-left:0}input{width:100%;accent-color:#58d4c0;cursor:pointer}
@media(max-width:740px){.grid{grid-template-columns:1fr;gap:0}main{padding:0 6px}th,td{font-size:12px;padding:8px 3px}#values{gap:6px;font-size:12px}.line{gap:8px}.line a{font-size:13px}button{padding:5px 8px}}
</style>
<main><nav><b>Grid5　/　8 秒全注意力</b><a href="../knee/real_review.html">真人回放 ↗</a></nav>
<h1>五项独立预测的测试结果</h1>
<p>冻结原版 V-JEPA ViT-B/16，五个网络分别读取 30 个时刻的空间特征，每 8 秒预测 240 个值。每项使用三个随机种子，训练 2,048 步后按验证集选取检查点。</p>
<h2>黑裙 · 1 分 19 秒附近</h2>
<div class="line"><button aria-pressed="true" id="pitch">骨盆俯仰</button><button aria-pressed="false" id="yaw">偏航</button><a id="wide">原取景回放</a><a id="zoom">竖裁回放</a></div>
<div class="line" id="values"><output id="time"></output><span></span><span></span><span></span></div>
<canvas aria-label="黑裙 77 至 82 秒的三个角度预测"></canvas><input id="frame" aria-label="选择回放帧" type="range" min="0" max="150" value="60">
<p>拖动时间条或点按曲线，再打开回放，可核对同一时刻。竖裁的输入在整段视频中使用同一位置。<strong>竖裁后偏航一度接近 175°，与画面不符。</strong> 三条曲线都是模型预测，真人没有角度真值。</p>
<div class="grid">%%TABLES%%</div>
<p>旧版使用 V4 偏航和俯仰、舞蹈版侧倾及 Unified 下蹲和摆臂。常规组从留出集随机抽 32 段，专项组抽 16 对。各版本使用同一段 30 FPS 渲染，再按各自的输入方式处理。两项动作以 0 至 1 的幅度计。偏航取最短圆周距离。评分统一使用新标签，结果包含监督定义、模型和数据的共同变化。</p>
<h2>俯仰补样的收益与代价</h2>
<p>以下两组共用新版架构和训练步数。对照组只使用原舞蹈，新版还使用 192 对补样与配对损失。按合成视频的独立留出人体统计，专项包含 32 对。方向命中只统计真实幅度至少 6° 的帧。</p>
<table><thead><tr><th>类型 · 窗口数</th><th>只用原舞蹈</th><th>加入配对</th><th>新版方向</th></tr></thead><tbody>%%PITCH%%</tbody></table>
<p>补样后，专项动作的方向命中由 %%DIR%%，普通舞蹈平均误差有所上升。专项中真实幅度不超过 1° 却预测到至少 5° 的比例由 %%FP%%。弯腰对照的骨盆俯仰保持 0°，不统计方向。</p>
<div class="line"><a href="pairs.jpg">配对抽检</a><a href="dance.jpg">舞蹈抽检</a><a href="comparison.json">新旧对照数据</a><a href="test.json">完整测试数据</a></div>
</main><script>
const data=%%DATA%%,canvas=document.querySelector('canvas'),range=document.querySelector('#frame'),out=document.querySelectorAll('#values span');
const colors=['#c2cbdb','#48edc9','#fbc169'],names=['V4','新版','竖裁'];
let col=1;
function draw(){
 const i=+range.value,d=data[i],w=canvas.clientWidth,h=canvas.clientHeight,pr=devicePixelRatio||1;
 const ctx=canvas.getContext('2d');canvas.width=w*pr;canvas.height=h*pr;ctx.scale(pr,pr);
 const span=col===1?10:60,low=col===1?-10:-60,high=col===1?30:180;
 const X=j=>41+(w-62)*j/150,Y=z=>15+(h-45)*(high-z)/(high-low);
 ctx.font='12px system-ui';ctx.textAlign='right';ctx.fillStyle='#b9c9dc';
 for(let a=low;a<=high;a+=span){ctx.strokeStyle=a===0?'#697d94':'#2a384a';ctx.beginPath();ctx.moveTo(41,Y(a));ctx.lineTo(w-21,Y(a));ctx.stroke();ctx.fillText(a+'°',35,Y(a)+4)}
 ctx.textAlign='center';for(let j=0;j<=150;j+=30)ctx.fillText((77+j/30)+'s',X(j),h-9);
 ctx.strokeStyle='#7d92ac';ctx.beginPath();ctx.moveTo(X(i),10);ctx.lineTo(X(i),h-26);ctx.stroke();
 colors.forEach((c,j)=>{
  out[j].style.color=c;out[j].textContent=names[j]+' '+d[col+j].toFixed(2)+'°';
  ctx.strokeStyle=ctx.fillStyle=c;ctx.lineWidth=1.8;ctx.beginPath();
  data.forEach((row,k)=>{if(!k||Math.abs(row[col+j]-data[k-1][col+j])>180)ctx.moveTo(X(k),Y(row[col+j]));else ctx.lineTo(X(k),Y(row[col+j]))});ctx.stroke();
  ctx.beginPath();ctx.arc(X(i),Y(d[col+j]),3.4,0,Math.PI*2);ctx.fill();
 });
 document.querySelector('#time').value=d[0].toFixed(2)+' s';
 const link='../knee/real_review.html?clip=black&t='+d[0];
 document.querySelector('#wide').href=link;document.querySelector('#zoom').href=link+'&view=focus';
}
for(const [id,k] of [['pitch',1],['yaw',4]])document.getElementById(id).onclick=()=>{col=k;document.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.id===id)));draw()};
canvas.onclick=e=>{range.value=Math.round((e.offsetX-41)*150/(canvas.clientWidth-62));draw()};
range.oninput=draw;window.addEventListener('resize',draw);draw();
</script></html>"""
    def change(k):return f'{study["base_pitch"][k]:.1f}% 升至 {study["pitch"][k]:.1f}%'
    doc=doc.replace('%%TABLES%%',''.join(lines)).replace('%%PITCH%%',''.join(pitchlines)).replace('%%DATA%%',json.dumps(samples.round(5).tolist())).replace('%%DIR%%',change('direction_pct')).replace('%%FP%%',change('neutral_fp_pct'))
    (save/'report.html').write_text(doc,'utf8')
if __name__=='__main__':report()
