// Evaluate the 3D rig directly. No renderer, pixels, or vision model.
const fs=require('fs'),path=require('path'),W=path.resolve(__dirname,'../../work')
const T=require(path.join(W,'node_modules/three/build/three.cjs'))
const V=(...a)=>new T.Vector3(...a), Q=()=>new T.Quaternion()
let data,B,i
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
 let key='01'
 const {bones,bind,orig,model,home,map}=rigs[key]

 B=map
 for(const [name,r] of Object.entries(rigs))r.model.visible=key===name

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


}
const avatar=process.argv[2]==='--stdio' ? (process.argv[3] || '01') : '01'
if(!/^(?:m?\d{2}|p\d{3})$/.test(avatar))throw Error('Invalid avatar')
const glb=fs.readFileSync(path.join(W,avatar==='01'?'rocket/01.glb':
    (avatar.startsWith('p')?'rocket/procedural/':'rocket/')+avatar+'.glb'))
const g=JSON.parse(glb.subarray(20,20+glb.readUInt32LE(12)).toString())
const nodes=g.nodes.map(x=>{
 const o=new T.Bone()
 o.name=x.name||''
 if(x.translation)o.position.fromArray(x.translation)
 if(x.rotation)o.quaternion.fromArray(x.rotation)
 if(x.scale)o.scale.fromArray(x.scale)
 if(x.matrix)new T.Matrix4().fromArray(x.matrix).decompose(o.position,o.quaternion,o.scale)
 return o
})
g.nodes.forEach((x,j)=>{for(const child of x.children||[])nodes[j].add(nodes[child])})
const scene=new T.Group()
for(const j of g.scenes[g.scene||0].nodes)scene.add(nodes[j])
rigs['01']=rig(scene)
const joints=['Head','LeftEye','RightEye','Neck','Spine2',...['Arm','ForeArm','Hand','UpLeg','Leg','Foot'].flatMap(x=>['Left'+x,'Right'+x])]
// Single packed clip for the motion attribute extractor. No files are written in this mode.
const pipe=process.argv[2]==='--stdio'
const all=pipe?{stdin:fs.readFileSync(0)}:{...JSON.parse(fs.readFileSync(path.join(W,'multiclips.txt'))),...JSON.parse(fs.readFileSync(path.join(W,'test15.txt')))}
for(const [id,value] of Object.entries(all)){
 const b=Buffer.from(value,'base64'); data=new Float32Array(b.buffer,b.byteOffset,b.byteLength/4)
 const n=data.length/87,out=new Float32Array(n*51)
 for(i=0;i<n;i++){
   // Discard all precomputed target channels. Only skeletal animation tracks (10..86) are used.
   data.fill(0,i*87,i*87+10)
   pose()
   rigs['01'].model.updateMatrixWorld(true)
   for(let j=0;j<17;j++){
    const p=V().setFromMatrixPosition(B[joints[j]].matrixWorld)
    out.set([p.x,p.y,-p.z],i*51+3*j)
   }
 }
 if(pipe){fs.writeFileSync(1,Buffer.from(out.buffer));continue}
 fs.writeFileSync(path.join(W,'motion',id+'.bin'),Buffer.from(out.buffer))
 console.log(id,n)
}
