import * as T from 'three'
// Elliptic garment sections in the current skeleton's world coordinates.
export function wardrobe(scene,B){
 const V=(...v)=>new T.Vector3(...v),Q=()=>new T.Quaternion()
 const p=k=>B[k].getWorldPosition(V()),q=k=>B[k].getWorldQuaternion(Q())
 const group=new T.Group();scene.add(group)
 const mat=color=>new T.MeshStandardMaterial({color,side:T.DoubleSide,roughness:.92})
 const top=mat(0x108682),pants=mat(0x263857),trim=mat(0x0c514f),skirt=mat(0x364b74)
 const N=48
 function tube(count,material,depth=.014,freq=9){
  const geo=new T.BufferGeometry(),idx=[],a=new T.BufferAttribute(new Float32Array(count*N*3),3)
  for(let i=0;i<count-1;i++)for(let j=0;j<N;j++){
   let k=i*N+j,l=i*N+(j+1)%N
   idx.push(k,k+N,l,l,k+N,l+N)
  }
  geo.setIndex(idx);geo.setAttribute('position',a)
  const m=new T.Mesh(geo,material);m.frustumCulled=false;group.add(m)
  return rows=>{
   m.visible=!!rows;if(!rows)return
   rows.forEach(([center,rotation,w,d],i)=>{
    for(let j=0;j<N;j++){
     let u=2*Math.PI*j/N,dr=1+depth*(Math.cos(freq*u+i*.07)+.35*Math.cos(5*u-i*.21))
     const x=V(w*dr*Math.cos(u),0,d*dr*Math.sin(u)).applyQuaternion(rotation).add(center)
     a.setXYZ(i*N+j,x.x,x.y,x.z)
    }
   })
   a.needsUpdate=true;geo.computeVertexNormals()
  }
 }
 const torso=tube(11,top,.021),neck=tube(3,trim),hem=tube(3,trim),dress=tube(10,skirt,.055,16)
 const limbs=['Left','Right'].map(s=>({s,sleeve:tube(9,top),leg:tube(10,pants),cuff:tube(3,trim)}))
 const section=(o,r,h,w,d,z=0)=>[V(0,h,z).applyQuaternion(r).add(o),r,w,d]
 function between(a,b,u){return a.clone().lerp(b,u)}
 function joint(a,b,c,rot){
   let u=b.clone().sub(a).normalize(),v=c.clone().sub(b).normalize()
   let r=Q().setFromUnitVectors(V(0,1,0).applyQuaternion(rot),u).multiply(rot)
   let s=Q().setFromUnitVectors(u,v).multiply(r)
   return (t,w,d=w)=>[t<=1?between(a,b,t):between(b,c,t-1),r.clone().slerp(s,T.MathUtils.clamp((t-.75)*2,0,1)),w,d]
 }
 return mode=>{
  group.visible=mode!=='base';if(!group.visible)return
  let loose=mode==='loose',isDress=mode==='dress'
  let H=p('Hips'),R=q('Hips'),S=p('Spine'),U=q('Spine'),C=p('Spine2'),T2=q('Spine2'),A=p('Neck')
  const h=(...args)=>section(H,R,...args),c=(...args)=>section(C,T2,...args),collar=(...args)=>section(A,T2,...args)
  const edge=loose?-.122:isDress?.035:-.045,w=loose?.223:isDress?.164:.185,d=loose?.18:isDress?.136:.154
  torso([h(edge,w,d),h(edge+.025,w+.002,d+.002),h(.07,loose?.217:.166,loose?.17:.133),
   [S,R.clone().slerp(U,.55),loose?.211:.151,loose?.167:.13],
   section(S,U,.074,loose?.21:.162,loose?.177:.142,.008),
   c(-.055,loose?.21:.177,loose?.18:.154,.017),c(.015,loose?.219:.18,loose?.184:.163,.012),
   c(.078,loose?.221:.187,loose?.158:.137),c(.125,loose?.216:.185,.112,-.008),
   collar(-.006,.156,.085),collar(.016,.076,.073)])
  neck([collar(.009,.086,.079),collar(.024,.076,.073),collar(.03,.065,.063)])
  hem([h(edge-.004,w+.001,d+.002),h(edge+.006,w+.004,d+.004),h(edge+.013,w+.004,d+.004)])
  for(const {s,sleeve,leg,cuff} of limbs){
   const arm=joint(p(s+'Arm'),p(s+'ForeArm'),p(s+'Hand'),q(s+'Arm'))
   const l=joint(p(s+'UpLeg'),p(s+'Leg'),p(s+'Foot'),q(s+'UpLeg'))
   const e=loose?1.88:.62,r=loose?.061:.073
   sleeve([arm(-.22,.058),arm(-.1,.089),arm(0,loose?.101:.089),arm(.15,loose?.105:.084),arm(.3,loose?.10:.08),
   arm(loose?.87:.42,loose?.094:.079),arm(loose?1.2:.49,loose?.089:.076),arm(loose?1.76:.59,loose?.078:.075),arm(e,r)])
   cuff([arm(e-.024,r+.005),arm(e+.02,r+.003),arm(e+.055,r-.004)])
   leg([l(-.21,.084,.093),l(-.08,.104,.129),l(.11,.123,.14),l(.33,.114,.125),l(.69,.092,.096),l(.95,.08,.085),l(1.09,.08,.084),l(1.41,.076,.078),l(1.83,.061,.061),l(1.94,.052,.054)])
  }
  if(isDress){
   const rows=[]
   for(let j=0;j<10;j++){
    const u=j/9
    let mid=H.clone(),left=p('LeftUpLeg'),right=p('RightUpLeg')
    left.lerp(p('LeftLeg'),u);right.lerp(p('RightLeg'),u)
    let target=between(left,right,.5),orient=R.clone().slerp(Q().setFromUnitVectors(V(0,-1,0).applyQuaternion(R),target.clone().sub(H).normalize()).multiply(R),u*.62)
    let diff=left.clone().sub(right).applyQuaternion(orient.clone().invert())
    mid.add(V(0,.082-u*.6,0).applyQuaternion(orient)).lerp(target,.48*u)
    rows.push([mid,orient,.164+.14*u+.57*u*Math.abs(diff.x),.142+.145*u+.62*u*Math.abs(diff.z)])
   }
   dress(rows)
  }else dress(null)
 }
}
