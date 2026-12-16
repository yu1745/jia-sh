from pathlib import Path
src=Path('original.js').read_text()
src=src.replace('new GLTFLoader().parse(decode(MODEL),\'\',g=>{',"""const loader=new GLTFLoader()
loader.parse(decode(READY),'',ready=>{
loader.parse(decode(MODEL),'',g=>{""")
src=src.replace(' const dressModel=wardrobe',""" const robot=B,person={}
 ready.scene.traverse(o=>{
   if(o.isBone)person[o.name.replace('mixamorig','').replace(':','')]=o
   if(o.isMesh)o.frustumCulled=false
 })
 for(const [name,x] of [['LeftEye',3.1],['RightEye',-3.1]]){
    if(!person[name]){
      const marker=new T.Object3D();marker.position.set(x,6.4,9.3);person.Head.add(marker);person[name]=marker
    }
 }
 scenes[0].add(ready.scene)
 const dressModel=wardrobe""")
src=src.replace('fit=mode=>{if(mode!==prevMode)',"""fit=mode=>{
   const live=mode==='ready'
   B=live?person:robot
   ready.scene.visible=live;model.visible=!live
   $('modelInfo').textContent=live?'Michelle · 原装服饰':'Xbot · 对照组'
   if(live)mode='base'
   if(mode!==prevMode)""")
src=src.replace('function pose(){',"function pose(){\n fit($('wear').value)").replace(" fit($('wear').value)\n shadow.position"," shadow.position")
src+="\n},err=>{$('error').textContent=String(err)})\n"
Path('app.js').write_text(src)
temp=Path('original.html').read_text().replace('const MOVES=', 'const READY="__READY__",MOVES=').replace('Xbot · 骨骼重定向','<span id="modelInfo">准备中</span>').replace('<option value="base">原模型','<option value="ready" selected>现成服饰 · Michelle</option><option value="base">Xbot 原模型').replace('value="loose" selected','value="loose"')
Path('template.html').write_text(temp)
build=Path('oldbuild.cjs').read_text().replace(".replace('__MOVES__'",".replace('__READY__',()=>fs.readFileSync('readywear/Ready.glb').toString('base64')).replace('__MOVES__'")
Path('build.cjs').write_text(build)
cap=Path('oldcapture.js').read_text()
cap=cap[cap.index(' window.capture='):cap.index(' resize();load();')]
Path('capture.js').write_text(src.replace(' resize();load();',cap+' resize();load();'))
Path('makecap.cjs').write_text(build.replace('app.js','capture.js').replace('../outputs/viewer.html','capture.html'))
