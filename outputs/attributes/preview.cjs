// Smoke-test real skinned meshes and textures, including variants that share an appearance.
const fs=require('fs'),path=require('path')
const W=path.resolve(__dirname,'../../work')
const {chromium}=require(path.join(W,'node_modules/playwright'))
const html=`<meta charset=utf-8><style>body{margin:0;display:grid;grid-template-columns:repeat(6,1fr);background:#eff2f5;color:#182538;font:600 16px system-ui;text-align:center}div{padding-bottom:10px;border:2px solid white}img{display:block;width:100%}</style>
<script type="importmap">{"imports":{"three":"/node_modules/three/build/three.module.js"}}</script>
<script type=module>
import * as T from 'three'
import {GLTFLoader} from '/node_modules/three/examples/jsm/loaders/GLTFLoader.js'
const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true})
r.setSize(300,400)
const cam=new T.OrthographicCamera(-.78,.78,2.01,-.07,.1,10)
cam.position.z=4
const sc=new T.Scene()
sc.background=new T.Color(0xeff2f5)
const sun=new T.DirectionalLight(0xfff8ef,2.15)
sun.position.set(1,2.5,4)
sc.add(sun,new T.HemisphereLight(0xffffff,0xdfebff,1.9))
const loader=new GLTFLoader()
window.draw=async keys=>{
  for(const key of keys){
    const av=(await loader.loadAsync('/rocket/'+(key[0]==='p'?'procedural/':'')+key+'.glb')).scene
    sc.add(av)
    av.traverse(o=>{if(o.isMesh){o.frustumCulled=false;o.material.side=T.DoubleSide}})
    await r.compileAsync(sc,cam)
    r.render(sc,cam)
    r.getContext().finish()
    let div=document.createElement('div'),image=new Image()
    image.src=r.domElement.toDataURL()
    await image.decode()
    div.append(image,key)
    document.body.append(div)
    sc.remove(av)
    av.traverse(o=>{if(o.isMesh){o.material.map?.dispose();o.material.dispose();o.geometry.dispose()}})
  }
}
</script>`
async function run(){
 const shell=path.resolve(process.env.LOCALAPPDATA,'ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe')
 const browser=await chromium.launch({executablePath:fs.existsSync(shell)?shell:undefined,headless:true,args:['--enable-unsafe-swiftshader']})
 try{
  const p=await browser.newPage({viewport:{width:1296,height:952}})
  p.on('console',m=>{if(m.type()==='error')console.log(m.text())})
  p.on('pageerror',console.error)
  await p.route('**/*',async r=>{
    const loc=new URL(r.request().url()).pathname
    if(loc==='/')return r.fulfill({body:html,contentType:'text/html'})
    if(!/^\/(node_modules\/three\/|rocket\/)/.test(loc))return r.abort()
    return r.fulfill({path:path.join(W,loc)})
  })
  await p.goto('http://localhost/')
  await p.waitForFunction(()=>window.draw!==undefined)
  await p.evaluate(keys=>window.draw(keys),['11','12','13','14','15','17','07','08','m01','m04','m08','m12','p025','01','p017','p002','p007','p008'])
  await p.screenshot({path:path.join(__dirname,'avatars.jpg'),fullPage:true,quality:90})
 } finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})
