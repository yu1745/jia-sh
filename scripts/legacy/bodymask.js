import {garment} from './stressgarment.js'
import * as T from 'three'
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js'
const $=s=>document.getElementById(s), V=(...a)=>new T.Vector3(...a), Q=()=>new T.Quaternion(), stage=$('stage'),track=$('track'), colors=['#e5353b','#0aa45b','#2768fa']
const decode=s=>Uint8Array.from(atob(s),x=>x.charCodeAt(0)).buffer
const renderer=new T.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:true})
renderer.setPixelRatio(Math.min(2,devicePixelRatio))
stage.append(renderer.domElement)
let scenes=[new T.Scene(),new T.Scene()],cam=new T.PerspectiveCamera(33,1,.01,90)
const sun=new T.DirectionalLight(0xfffaff,2.1),fill=new T.DirectionalLight(0xdce9ff,1.8)
sun.position.set(4,7,3);fill.position.set(-4,3,-4)
for(const s of scenes){
 s.background=new T.Color(0xf1f5fa);s.fog=new T.Fog(0xf1f5fa,4.7,11)
 s.add(new T.HemisphereLight(0xffffff,0x939eb8,1.72),sun.clone(),fill.clone())
 const arr=[]
 for(let a=-10;a<=10;a+=.25)for(let b=-10;b<10;b+=1)arr.push(a,-.004,b,a,-.004,b+1,b,-.004,a,b+1,-.004,a)
 const grid=new T.LineSegments(new T.BufferGeometry().setAttribute('position',new T.Float32BufferAttribute(arr,3)),new T.LineBasicMaterial({color:0xd5dfec}))
 s.add(grid)
}
const axis=new T.Group(),dirs=[V(0,0,1),V(1,0,0),V(0,1,0)]
scenes[1].add(axis)
let tags=[]
function mesh(group,geo,color){const m=new T.Mesh(geo,new T.MeshBasicMaterial({color}));group.add(m);return m}
dirs.forEach((v,i)=>{
 let g=new T.Group();axis.add(g);g.quaternion.setFromUnitVectors(V(0,1,0),v)
 mesh(g,new T.CylinderGeometry(.026,.026,.64,28),colors[i]).position.y=.32
 mesh(g,new T.ConeGeometry(.076,.19,32),colors[i]).position.y=.73
 let tag=document.createElement('span');tag.className='tag';tag.textContent='XYZ'[i];tag.style.color=colors[i];stage.append(tag);tags.push(tag)
 scenes[1].add(new T.ArrowHelper(v,V(),.28,colors[i],.06,.035))
})
mesh(axis,new T.SphereGeometry(.052,24,16),0x293950)
const line=new T.Line(new T.BufferGeometry(),new T.LineBasicMaterial({color:0x5684c3,transparent:true,opacity:.75}))
const drop=new T.Line(new T.BufferGeometry(),new T.LineDashedMaterial({color:0x778698,dashSize:.035,gapSize:.025}))
const ring=mesh(scenes[1],new T.RingGeometry(.084,.098,48),0x6a83ab);ring.rotation.x=-Math.PI/2
scenes[1].add(line,drop)
const shadowCanvas=document.createElement('canvas');shadowCanvas.width=shadowCanvas.height=128
let c=shadowCanvas.getContext('2d'),gr=c.createRadialGradient(64,64,0,64,64,64)
gr.addColorStop(0,'#1d334e66');gr.addColorStop(1,'#1d334e00');c.fillStyle=gr;c.fillRect(0,0,128,128)
const shadow=new T.Mesh(new T.PlaneGeometry(1.35,.76),new T.MeshBasicMaterial({map:new T.CanvasTexture(shadowCanvas),transparent:true,depthWrite:false}))
shadow.rotation.x=-Math.PI/2;scenes[0].add(shadow)
let B={},data,n,i=0,t=0,playing=false,az=.64,el=.245,dist=4.25,follow=true,points=[],last=0
let ros=true;let metrics=['X　左右','Y　上下','Z　前后','Pitch　俯仰','Yaw　偏航','Roll　侧倾'].map((name,k)=>{
 const m=document.createElement('div');m.className='metric';m.innerHTML='<small><i style="background:'+colors[[1,2,0,1,2,0][k]]+'"></i>'+name+'</small><strong></strong>';$('metrics').append(m);return m.lastChild
})
const pos=(f,k=0)=>V(data[f*87+k],data[f*87+k+1],-data[f*87+k+2]).multiplyScalar(.105)
function rot(k){let j=i*87+k;return Q().set(-data[j],-data[j+1],data[j+2],data[j+3]).normalize()}
function world(b,q){b.quaternion.copy(b.parent.getWorldQuaternion(Q()).invert().multiply(q))}
const rigs={}
function rig(model){
 const bones={},bind={},orig={}
 model.updateMatrixWorld(true)
 model.traverse(o=>{
  if(o.isMesh){o.frustumCulled=false;o.material.side=T.DoubleSide;o.material.roughness=.91;o.material.metalness=0}
  if(!o.isBone)return
  let k=o.name.replace(/^Bip01/,'').replace(/[_ ]/g,'')
  bones[k]=o;bind[k]=o.getWorldQuaternion(Q());orig[k]=o.getWorldPosition(V())
 })
 const home=model.position.clone()
 const map={Head:bones.Head,Neck:bones.Neck,Spine2:bones.Spine2}
 for(const s of ['Left','Right']){
  for(const [a,b] of Object.entries({Arm:'UpperArm',ForeArm:'Forearm',Hand:'Hand',UpLeg:'Thigh',Leg:'Calf',Foot:'Foot'}))map[s+a]=bones[s[0]+b]
  let eye=new T.Object3D();eye.position.copy(bones.Head.worldToLocal(orig.Head.clone().add(V(s==='Left'?.031:-.031,.076,.109))));bones.Head.add(eye);map[s+'Eye']=eye
 }
 return {bones,bind,orig,model,home,map}
}
function pose(){
 let key=$('wear').value
 const {bones,bind,orig,model,home,map}=rigs[key]
 rigs[key].cut($('sleeve').value,$('pants').value)
 B=map
 for(const [name,r] of Object.entries(rigs))r.model.visible=key===name
 $('modelInfo').textContent='Rocketbox · '+key
 const root=pos(i,10)
 model.position.copy(home).add(root)
 const set=(name,delta)=>world(bones[name],delta.clone().multiply(bind[name]))
 const upper=rot(17),chest=upper.clone().multiply(rot(21)),neck=chest.clone().multiply(rot(25))
 set('Pelvis',rot(13));set('Spine1',upper);set('Spine2',chest);set('Neck',neck);set('Head',neck.clone().multiply(rot(29)))
 for(let a=0;a<2;a++){
   let s=a?'R':'L',sign=a?-1:1,k=33+a*27
   const aim=(name,child,delta,direction)=>{
    const from=orig[s+child].clone().sub(orig[s+name]).normalize()
    set(s+name,delta.clone().multiply(Q().setFromUnitVectors(from,direction.clone().normalize())))
   }
   const sh=chest.clone().multiply(rot(k)),arm=sh.clone().multiply(rot(k+4)),elbow=arm.clone().multiply(rot(k+8))
   const rest=V(sign*.814,-.581,0)
   set(s+'Clavicle',sh);aim('UpperArm','Forearm',arm,rest);aim('Forearm','Hand',elbow,rest)
   set(s+'Hand',elbow.clone().multiply(rot(k+12)).multiply(Q().setFromUnitVectors(orig[s+'Hand'].clone().sub(orig[s+'Forearm']).normalize(),rest.clone().normalize())))
   const h=bones[s+'Thigh'].getWorldPosition(V()),target=orig[s+'Foot'].clone().add(pos(i,k+20))
   const L=orig[s+'Thigh'].distanceTo(orig[s+'Calf']),M=orig[s+'Foot'].distanceTo(orig[s+'Calf'])
   const dir=target.sub(h),d=T.MathUtils.clamp(dir.length(),Math.abs(L-M)+.001,L+M-.0001);dir.normalize()
   const ref=rot(13).multiply(rot(k+16)),bend=V().crossVectors(dir,V(1,0,0).applyQuaternion(ref)).normalize()
   const along=(L*L+d*d-M*M)/(2*d),mid=dir.clone().multiplyScalar(along).addScaledVector(bend,Math.sqrt(Math.max(0,L*L-along*along)))
   const align=(name,child,to)=>{
     const from=orig[s+child].clone().sub(orig[s+name]).normalize().applyQuaternion(ref)
     set(s+name,Q().setFromUnitVectors(from,to.normalize()).multiply(ref))
   }
   align('Thigh','Calf',mid.clone());align('Calf','Foot',dir.multiplyScalar(d).sub(mid));set(s+'Foot',rot(k+23))
 }

 shadow.position.set(root.x,.003,root.z)
 axis.position.copy(points[i]);axis.quaternion.copy(rot(3))
 ring.position.copy(points[i]);ring.position.y=.003
 drop.geometry.setFromPoints([ring.position,axis.position]);drop.computeLineDistances();drop.frustumCulled=false
 let start=Math.max(0,i-119);line.geometry.setDrawRange(start,i-start+1)
}
function clock(f){return Math.floor(f/1800)+':'+String(Math.floor(f/30)%60).padStart(2,'0')+'.'+String(Math.floor((f%30)*100/30)).padStart(2,'0')}
function graph(){
 let w=track.width=track.clientWidth*2,h=track.height=96,ctx=track.getContext('2d'),x=i*w/(n-1)
 ctx.fillStyle='#f0f4fa';ctx.fillRect(0,8,w,80)
 ctx.fillStyle='#dbe7ff';ctx.fillRect(0,8,x,80)
 ctx.beginPath();for(let j=0;j<w;j++)ctx.lineTo(j,(ros?14:82)+(ros?1:-1)*(data[87*Math.round(j*(n-1)/w)+8]-low)*68/range)
 ctx.lineWidth=2;ctx.strokeStyle='#7192cb';ctx.stroke();ctx.fillStyle='#1752df';ctx.fillRect(x-2,0,4,h);ctx.beginPath();ctx.arc(x,9,9,0,7);ctx.fill()
 track.setAttribute('aria-valuenow',i)
}
function render(){
 if(!data)return
 const w=stage.clientWidth/2,h=stage.clientHeight
 cam.aspect=w/h;cam.updateProjectionMatrix()
 let center=V(0,.99,0)
 if(follow){
  let a=Math.max(0,i-20),z=Math.min(i+20,n-1)
  for(let j=a;j<=z;j++){center.x+=rawPoints[j].x/(z-a+1);center.z+=rawPoints[j].z/(z-a+1)}
 }
 const r=(dist+Math.max(0,rawPoints[i].y-1.08)*2.8)*Math.max(1,.79/cam.aspect)
 cam.position.set(Math.sin(az)*Math.cos(el),Math.sin(el),Math.cos(az)*Math.cos(el)).multiplyScalar(r).add(center);cam.lookAt(center)
 renderer.setScissorTest(true)
 scenes.forEach((s,j)=>{
  if(j&&norm){
   const radius=dist*1.52*Math.max(1,1.03/cam.aspect)
   cam.position.set(Math.sin(az)*Math.cos(el),Math.sin(el),Math.cos(az)*Math.cos(el)).multiplyScalar(radius).add(V(0,1.04,0))
   cam.lookAt(0,1.04,0)
  }else{cam.position.add(j?V():offset);cam.lookAt(center.clone().add(j?V():offset))}
  s.fog.near=(j&&norm?cam.position.distanceTo(V(0,1.04,0)):r)+.4;s.fog.far=s.fog.near+5.6
  renderer.setViewport(j*w,0,w,h);renderer.setScissor(j*w,0,w,h);renderer.render(s,cam)
  if(!j)cam.position.sub(offset)
 })
 tags.forEach((tag,k)=>{
   const p=axis.localToWorld(dirs[k].clone().multiplyScalar(.915)).project(cam)
   tag.style.left=(w*(1.5+p.x/2)-5)+'px';tag.style.top=(h*(.5-p.y/2)-9)+'px';tag.hidden=Math.abs(p.x)>.96||Math.abs(p.y)>.96
 })
}
function show(f){
 i=Math.min(n-1,Math.max(0,Math.floor(f)));pose()
 metrics.forEach((m,k)=>{
 let idx=(ros?[2,0,1,9,7,8]:[0,1,2,7,8,9])[k]
 let v=(norm&&idx<3?xyz[i*3+idx]:data[i*87+idx])*(ros?[-1,1,1,1,-1,-1][k]:1)
 m.textContent=v.toFixed(k<3?3:1)+(k<3?'':'°')
 m.previousSibling.innerHTML='<i style="background:'+colors[(ros?[0,1,2,0,1,2]:[1,2,0,1,2,0])[k]]+'"></i>'+(ros?['X　前后','Y　左右','Z　上下','Roll　侧倾','Pitch　俯仰','Yaw　偏航']:['X　左右','Y　上下','Z　前后','Pitch　俯仰','Yaw　偏航','Roll　侧倾'])[k]
 })
 $('time').textContent=clock(i)+' / '+clock(n-1);$('frame').textContent='第 '+(i+1)+' / '+n+' 帧'
 graph();render()
}
let offset,low,range,rawPoints,xyz,norm=true
function updateUnits(){
 const mode=$('units').value,clip=MOVES[$('clip').value]
 norm=mode!=='raw'
 xyz=norm?new Float32Array(decode(clip[mode])):null
 points=norm?rawPoints.map((_,f)=>V(xyz[f*3],xyz[f*3+1],-xyz[f*3+2]).multiplyScalar(.64).add(V(0,1.04,0))):rawPoints
 $('unitnote').textContent=mode==='return'?'XYZ ±1 · '+clip.seconds+' 秒回中 · 片尾 '+clip.fade+' 秒归零':(norm?'XYZ 按各轴峰值归一化至 [−1, 1]':'位移沿用 MMD 单位')
 line.geometry.dispose();line.geometry=new T.BufferGeometry().setFromPoints(points)
}
function load(){
 data=new Float32Array(decode(CLIPS[$('clip').value]));n=data.length/87
 track.setAttribute('aria-valuemax',n-1);offset=pos(0,10);offset.y=0
 rawPoints=Array.from({length:n},(_,f)=>pos(f).add(V(0,1.04+pos(0,10).y,0)))
 updateUnits()
 const yaw=points.map((_,j)=>data[j*87+8]);low=Math.min(...yaw);range=Math.max(1,Math.max(...yaw)-low)
 t=0;show(0)
}
const icon=d=>'<svg width="18" height="18" viewBox="0 0 20 20" fill="currentColor"><path d="'+d+'"/></svg>'
function play(on){playing=on;last=performance.now();$('play').innerHTML=icon(on?'M4 3H8V17H4ZM12 3H16V17H12Z':'M5 2L18 10L5 18Z')}
function seek(f){play(false);show(f);t=i}
function tick(now){
 if(playing){
  t+=Math.max(0,now-last)*.03*Number($('speed').value)
  if(t>=n){if($('loop').classList.contains('on'))t%=n;else{t=n-1;play(false)}}
  if(Math.floor(t)!==i)show(t)
 }
 last=now;requestAnimationFrame(tick)
}
Promise.all(Object.entries(MODELS).map(async ([name,encoded])=>{
 const g=await new GLTFLoader().parseAsync(decode(encoded),'')
 rigs[name]=rig(g.scene);rigs[name].cut=garment(g.scene,name);scenes[0].add(g.scene)
})).then(()=>{
 $('sleeve').onchange=$('pants').onchange=$('wear').onchange=()=>show(i)
 $('error').textContent=''
 function resize(){renderer.setSize(stage.clientWidth,stage.clientHeight,false);if(data){graph();render()}}
 renderer.domElement.addEventListener('webglcontextrestored',()=>requestAnimationFrame(render))
 window.capture=(id,f,wear,angle=0,dist=9,sleeve="0",pants="0")=>{
  play(false);if(window.curr!==id){window.curr=id;data=new Float32Array(decode(CLIPS[id]));n=data.length/87;points=Array.from({length:n},(_,f)=>pos(f))}
  $('wear').value=wear;$('sleeve').value=sleeve;$('pants').value=pants;i=f;const avatar=rigs[wear].model;avatar.rotation.y=0;pose()
  const pelvis=rigs[wear].bones.Pelvis
  const origin=pelvis.getWorldPosition(V())
  avatar.rotation.y=0
  avatar.position.add(origin.clone().sub(pelvis.getWorldPosition(V())))
  const scene=scenes[0]
  shadow.visible=false;scene.children.find(o=>o.isLineSegments).visible=false
  scene.fog=new T.Fog(0xd0d5da,50,100);scene.background=null;renderer.setClearColor(0,0)
  const cfg=window.cfg
  let idx=0
  for (const l of scene.children.filter(o=>o.isLight)){
    if(l.isHemisphereLight) l.intensity=cfg.ambient
    else {
      l.color.set(cfg.light)
      l.intensity=idx?cfg.key*.36:cfg.key
      l.position.set((idx?-1:1)*Math.cos(cfg.az)*5,idx?2:6,(idx?-1:1)*Math.sin(cfg.az)*5)
      idx++
    }
  }
  avatar.traverse(o=>{if(o.isMesh&&o.material.name.includes('body')){o.material.color.set(cfg.tint);o.material.roughness=cfg.rough}})


  const k=f-cfg.start,L=144,A=256,x=(k%10)*L,y=(9-Math.floor(k/10))*A
  if(k===0){
    renderer.setPixelRatio(1);renderer.setSize(L*10,A*10,false)
    renderer.setScissorTest(true)
    if(window.lastBG)window.lastBG.dispose()
    window.lastBG=new T.CanvasTexture(window.back)
    window.lastBG.colorSpace=T.SRGBColorSpace
  }
  if(cfg.shift){const d=cfg.shift[k];avatar.position.x-=d*Math.sin(angle);avatar.position.z-=d*Math.cos(angle)}
  scene.background=null
  renderer.setViewport(x,y,L,A);renderer.setScissor(x,y,L,A)
  cam.aspect=L/A;cam.fov=cfg.fov;cam.position.set(dist*Math.sin(angle),cfg.height,dist*Math.cos(angle));cam.position.x+=cfg.offset*Math.cos(angle);cam.position.z-=cfg.offset*Math.sin(angle);
  cam.lookAt(cfg.offset*Math.cos(angle),cfg.aim,-cfg.offset*Math.sin(angle));cam.clearViewOffset();cam.updateMatrixWorld()
  renderer.render(scene,cam)
  if(cfg.cut!==null){
    const edge=.5+(cfg.height-cfg.cut)/(2*Math.tan(cfg.fov*Math.PI/360)*dist)
    renderer.setScissor(x,y,L,Math.max(0,Math.round((1-edge)*L)))
    renderer.setClearColor(0x202020,1);renderer.clear(true,false,false)
  }
  if(k===99){
  const gl=renderer.getContext(),width=1440,height=2560
  const pixels=new Uint8Array(width*height*4)
  gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,pixels)
  const data=new Uint8ClampedArray(width*height*4)
  for(let i=0;i<width*height;i++){
    const a=pixels[i*4+3]
    data[i*4]=a;data[i*4+1]=a;data[i*4+2]=a;data[i*4+3]=255
  }
  const cv=document.createElement('canvas');cv.width=width;cv.height=height
  cv.getContext('2d').putImageData(new ImageData(data,width,height),0,0)
  return cv.toDataURL('image/png').split(',')[1]
}
 }
 window.gpuName=()=>{const gl=renderer.getContext();return gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)}
  resize();load();new ResizeObserver(resize).observe(stage)
 $('clip').onchange=load
 $('units').onchange=()=>{updateUnits();show(i)}
 $('coords').onchange=()=>{ros=$('coords').value==='ROS';show(i)}
 $('prev').innerHTML=icon('M3 3H5V17H3ZM17 3L6 10L17 17Z')
 $('next').innerHTML=icon('M15 3H17V17H15ZM3 3L14 10L3 17Z')
 $('prev').onclick=()=>seek(i-1);$('next').onclick=()=>seek(i+1)
 $('play').onclick=()=>{if(i===n-1)t=0;play(!playing)}
 $('loop').onclick=()=>$('loop').classList.toggle('on')
 $('trail').onclick=()=>{line.visible=$('trail').classList.toggle('on');render()}
 $('follow').onclick=()=>{follow=$('follow').classList.toggle('on');dist=follow?4.25:7.5;render()}
 $('reset').onclick=()=>{az=.64;el=.245;dist=follow?4.25:7.5;render()}
 let x,y
 stage.onpointerdown=e=>{stage.setPointerCapture(e.pointerId);x=e.clientX;y=e.clientY}
 stage.onpointermove=e=>{if(stage.hasPointerCapture(e.pointerId)){az-=(e.clientX-x)*.009;el=T.MathUtils.clamp(el+(e.clientY-y)*.007,-.1,1.45);x=e.clientX;y=e.clientY;render()}}
 stage.onwheel=e=>{e.preventDefault();dist=T.MathUtils.clamp(dist*Math.exp(e.deltaY*.001),1.6,15);render()}
 function scrub(e){seek(Math.round((e.clientX-track.getBoundingClientRect().left)/track.clientWidth*(n-1)))}
 track.onpointerdown=e=>{track.setPointerCapture(e.pointerId);scrub(e)}
 track.onpointermove=e=>{if(track.hasPointerCapture(e.pointerId))scrub(e)}
 document.onkeydown=e=>{if(e.target.tagName==='SELECT')return;let a={Space:'play',ArrowLeft:'prev',ArrowRight:'next'}[e.code];if(a){e.preventDefault();$(a).click()}}
 document.onvisibilitychange=()=>{if(document.hidden)play(false)}
 play(!matchMedia('(prefers-reduced-motion: reduce)').matches);requestAnimationFrame(tick)
}).catch(err=>{console.error(err);$('error').textContent=String(err)})
