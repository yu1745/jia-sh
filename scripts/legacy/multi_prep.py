from pathlib import Path
src=Path('prep.py').read_text()
s=src[:src.index("b=Path('Xbot")]+src[src.index('side='):]
s=s.replace('[1,3,12]','[1,3,4,5,6,7,8,9,10,11,12]').replace("Path('clips.txt')","Path('multiclips.txt')")
exec(s)
src=Path('angles.js').read_text().replace('angle=0,sleeve','angle=0,dist=9,sleeve')
src=src.replace("if($('clip').value!=id){$('clip').value=id;load()}","if(window.curr!==id){window.curr=id;data=new Float32Array(decode(CLIPS[id]));n=data.length/87;points=Array.from({length:n},(_,f)=>pos(f))}")
src=src.replace('avatar.position.add(origin.sub(pelvis.getWorldPosition(V())))','avatar.position.add(origin.clone().sub(pelvis.getWorldPosition(V())))')
src=src.replace('cam.position.set(0,1.05,9);cam.lookAt(0,1.05,0)','cam.position.set(dist*Math.sin(angle),1.05,dist*Math.cos(angle));cam.lookAt(0,1.05,0)').replace('avatar.rotation.y=angle','avatar.rotation.y=0')
src=src.replace('xy.flat().concat(box)','xy.flat().concat(box).concat([-origin.clone().applyMatrix4(cam.matrixWorldInverse).z])')
Path('multi.js').write_text(src)
Path('makemulti.cjs').write_text(Path('makeangles.cjs').read_text().replace('angles','multi').replace('clips.txt','multiclips.txt'))
src=Path('angles.cjs').read_text().replace('angles.html','multi.html')
src=src[:src.index('for(const [id,n]')]+"""
const ids=process.argv[2]==='test'?[11]:[1,3,4,5,6,7,8,9,10]
for(const id of ids){
 const n=JSON.parse(fs.readFileSync('../outputs/labels/'+id+'.json')).frames
 for(let k=0;k<8;k++){
 const start=Math.floor((n-180)*(k+.5)/8)
 for(let view=0;view<2;view++){
 const theta=view?((k*137.508+id*71)%360)*Math.PI/180:0
 const distance=view?7.8+((id*5+k*11)%24)/10:9
 const wear=view?['01','07','08'][(id+k)%3]:'01'
 const chunk=await p.evaluate(([id,start,theta,distance,wear])=>{
 let out=[]
 for(let j=start;j<start+100;j+=4){
 let [pose,img]=window.capture(String(id),j,wear,theta,distance)
 out.push([j,pose,img])
 }
 return out
 },[id,start,theta,distance,wear])
 process.stdout.write(JSON.stringify([id,k,view,theta,distance,wear,chunk])+'\\n')
 }
 }
}
"""+src[src.index('}finally'):]
Path('multi.cjs').write_text(src)
s=Path('../outputs/training/features.py').read_text().split('t=time.perf_counter()')[0]
Path('../outputs/training/dino_backbone.py').write_text(s)
