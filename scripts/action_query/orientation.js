const rotations=ORIENTATION_JSON;
const axisCanvas=document.createElement('canvas');
axisCanvas.style.cssText='position:absolute;inset:0;width:100%;height:100%;pointer-events:none';
el('main').insertBefore(axisCanvas,el('aside'));
const orientationColors=['#ff8570','#59e0ff','#ffe36a'];
const switches=['偏航','俯仰','胯部侧倾'].map((name,i)=>{
 const label=document.createElement('label');
 label.innerHTML='<input type=checkbox checked>'+name;
 label.style.color=orientationColors[i];el('#toggles').append(label);
 return label.firstChild;
});
const keyLine=document.createElement('div');
keyLine.textContent='V4 朝向 · 偏航 ±180°，向右为正 · 俯仰 ±90°，前倾向下为正 · 黄线为侧倾';
el('#note').before(keyLine);
function drawAxes(t,W,H,x,y,l){
 const [showYaw,showPitch,showRoll]=switches.map(s=>s.checked);
 axisCanvas.hidden=!(showYaw||showPitch||showRoll);
 if(axisCanvas.hidden||!W||!H)return;
 const path=rotations[src.value==='portrait'?'red':src.value];
 const u=Math.min(path.length-1,Math.max(0,t*30)),j=Math.floor(u);
 const deg=path[j].map((a,i)=>a+(u-j)*(path[Math.min(j+1,path.length-1)][i]-a));
 deg[0]=((deg[0]+180)%360+360)%360-180;
 const ratio=window.devicePixelRatio||1;
 if(axisCanvas.width!==Math.round(W*ratio)||axisCanvas.height!==Math.round(H*ratio)){
  axisCanvas.width=Math.round(W*ratio);axisCanvas.height=Math.round(H*ratio);
 }
 const c=axisCanvas.getContext('2d');
 c.setTransform(ratio,0,0,ratio,0,0);c.clearRect(0,0,W,H);
 const clamp=(a,b,h)=>Math.max(b,Math.min(h,a));
 const size=Math.max(24,Math.min(l*H*.46,W*.22,H*.19));
 const ox=clamp(x*W,10,W-10),oy=clamp(y*H,10,H-40);
 const ink='#07111fe0',fmt=a=>(a>0?'+':'')+a.toFixed(1)+'°';
 const text=(s,x,y,color)=>{c.fillStyle=color;c.fillText(s,x,y)};
 c.font='bold 11px monospace';c.textAlign='center';c.textBaseline='middle';
 function box(x,y,w,h){
  c.fillStyle=ink;c.beginPath();c.roundRect(x-w/2,y-h/2,w,h,5);c.fill();
 }
 function track(x,y,len,v,col){
  c.fillStyle='#ffffff42';c.fillRect(x-len/2,y-3,len,6);
  c.fillStyle=col;c.fillRect(x,y-3,clamp(v,-1,1)*len/2,6);
  c.fillStyle='white';c.fillRect(x-.75,y-5,1.5,10);
 }
 if(showRoll){
  const half=Math.min(size*1.14,W*.29),width=clamp(size*.048,2.5,5);
  c.save();c.translate(ox,oy);c.rotate(-deg[2]*Math.PI/180);c.lineCap='round';
  c.beginPath();c.moveTo(-half,0);c.lineTo(half,0);
  c.strokeStyle=ink;c.lineWidth=width+2.5;c.stroke();
  c.strokeStyle=orientationColors[2];c.lineWidth=width;c.stroke();
  c.restore();
 }
 const bx=clamp(ox,69,W-69),by=clamp(oy-Math.max(25,size*.50),13,H-80);
 if(showYaw){
  box(bx,by,132,22);text('偏航',bx-49,by,orientationColors[0]);
  track(bx-11,by,46,deg[0]/180,orientationColors[0]);
  text(fmt(deg[0]),bx+38,by,orientationColors[0]);
 }
 if(showPitch){
  const px=clamp(Math.max(ox+size*1.38,bx+98),28,W-28);
  const py=clamp(oy+size*.43,42,H-96);
  box(px,py,51,80);text('俯仰',px,py-30,orientationColors[1]);
  c.save();c.translate(px,py);c.rotate(Math.PI/2);
  track(0,0,40,deg[1]/90,orientationColors[1]);c.restore();
  text(fmt(deg[1]),px,py+30,orientationColors[1]);
 }
 if(showRoll){
  const ry=clamp(oy+Math.max(18,size*.34),14,H-20);
  box(bx,ry,76,19);text('侧倾 '+fmt(deg[2]),bx,ry,orientationColors[2]);
 }
 axisCanvas.setAttribute('aria-label',deg.map((a,i)=>switches[i].checked?['偏航','俯仰','侧倾'][i]+fmt(a):'').join(' '));
}
