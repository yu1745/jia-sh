// Match score.combine on the excerpt plus the original Gaussian boundary halo.
for(const key of keys.filter(key=>key!=='turn')){
 const opt=document.createElement('option');opt.value=key;opt.textContent=cfg.rules[key].label;$('rule').append(opt)
}
let lo=90,hi=90
function initEdit(){
 const o=data[k];o.edits??=[];lo=hi=t
 $('rule').value=o.key==='turn'?'twist':o.key
 setLevel();note()
}
function note(){
 const o=data[k]
 $('first').textContent='首帧 '+(o.start+lo);$('last').textContent='末帧 '+(o.start+hi)
 $('msg').textContent=lo>hi?'首帧应早于或等于末帧。':'本段已修正 '+o.edits.length+' 次，导出前仅在当前页面保留。CSV 为原始结果。'
 $('apply').disabled=lo>hi
 $('undo').disabled=$('download').disabled=!o.edits.length
}
function setLevel(){
 const i=keys.indexOf($('rule').value)
 $('level').min=cfg.rules[keys[i]].label.includes(' / ')?-100:0
 $('level').value=Math.round(data[k].strength[t][i]*100);$('num').textContent=(+$('level').value/100).toFixed(2)
}
$('rule').onchange=setLevel
$('level').oninput=()=>$('num').textContent=(+$('level').value/100).toFixed(2)
$('first').onclick=()=>{lo=t;note()}
$('last').onclick=()=>{hi=t;note()}
function recalc(o){
 const raw=o.raw.map(row=>row.slice()),pad=(raw.length-o.axes.length)/2
 for(const e of o.edits){
  const i=keys.indexOf(e.rule)
  for(let f=e.frames[0];f<e.frames[1];f++)raw[f-o.start+pad][i]=e.value
 }
 const w=Array.from({length:2*pad+1},(_,i)=>pad?Math.exp(-.5*((i-pad)/(30*cfg.smoothing_s))**2):1)
 const total=w.reduce((a,b)=>a+b,0)
 for(let f=0;f<o.axes.length;f++){
  const s=o.strength[f]=keys.map((_,i)=>w.reduce((v,r,p)=>v+r*raw[f+p][i],0)/total)
  let a=cfg.axes.map((_,i)=>keys.reduce((v,key,h)=>v+cfg.rules[key].mix[i]*s[h],0))
  const y=o.heading[f]*Math.PI/180
  const x=a[0]*Math.cos(y)-a[1]*Math.sin(y)
  a[1]=a[0]*Math.sin(y)+a[1]*Math.cos(y);a[0]=x;a[5]+=o.heading[f]
  o.axes[f]=a.map((v,i)=>cfg.limits[i]==null?v:Math.max(-cfg.limits[i],Math.min(cfg.limits[i],v)))
 }
 note();draw()
}
$('apply').onclick=()=>{
 const o=data[k];o.edits.push({rule:$('rule').value,frames:[lo+o.start,hi+o.start+1],value:+$('level').value/100})
 recalc(o)
}
$('undo').onclick=()=>{data[k].edits.pop();recalc(data[k])}
$('download').onclick=()=>{
 const o=data[k],a=document.createElement('a')
 a.download=o.id+'.json';a.href=URL.createObjectURL(new Blob([JSON.stringify(o.edits,null,2)],{type:'application/json'}))
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
