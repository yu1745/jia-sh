from pathlib import Path
src=Path('garment.js').read_text().replace('   float sleeve=t-cut.x;', '''   float cloth=step(.13,h)*step(h,1.43)*(1.-step(.56,abs(vBind.x)));
   diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.006,.007,.009)+.008*diffuseColor.rgb,cloth*cut.w);
   float sleeve=t-cut.x;''').replace('  u.value.y=Number(p)','  u.value.y=Number(p);u.value.w=window.black?1:0')
Path('stressgarment.js').write_text(src)
s=Path('fullmulti.js').read_text().replace('./garment.js','./stressgarment.js').replace("  renderer.render(scene,cam)","""  renderer.render(scene,cam)
  const copy=document.createElement('canvas');copy.width=768;copy.height=768
  const ctx=copy.getContext('2d')
  ctx.drawImage(renderer.domElement,0,0)
  const scale=box[2]*768
  const x0=origin.clone().project(cam)
  // A short occluder crossing the waist. Head and legs stay in view.
  if(window.phase>=0 && window.phase<1){
    const x=(x0.x+1)*384+(window.phase-.5)*scale*.78
    ctx.fillStyle='#748795'
    ctx.fillRect(x-scale*.14,(1-x0.y)*384-.12*scale,scale*.28,scale*.18)
  }
  window.occluded=copy.toDataURL('image/jpeg',.93).split(',')[1]""")
Path('stress.js').write_text(s)
Path('makestress.cjs').write_text(Path('make15.cjs').read_text().replace('fullmulti.js','stress.js').replace('test15.html','stress.html'))
s=Path('test15.cjs').read_text().replace('test15.html','stress.html').replace("fs.mkdirSync('test15'","fs.mkdirSync('stress'")
s=s[:s.index('for(const start of')]+"""
for(const start of [300,1800,3960])for(const dark of [0,1]){
 for(let j=0;j<100;j++){
   const [normal,mask]=await p.evaluate(([f,d,j])=>{
    window.black=d;window.phase=(j-25)/50
    const a=window.capture('15',f,'01',0,9)
    return [a[1],window.occluded]
   },[start+j,dark,j])
   for(const [m,img] of [[0,normal],[1,mask]])fs.writeFileSync('stress/'+start+'_'+dark+'_'+m+'_'+j+'.jpg',Buffer.from(img,'base64'))
 }
 console.log(start,dark)
}
"""+s[s.index('}finally'):]
Path('stress.cjs').write_text(s)
