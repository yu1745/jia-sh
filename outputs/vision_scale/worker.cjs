const fs=require('fs'),path=require('path'),{chromium}=require(path.resolve('node_modules/playwright'))
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:process.env.SOFTWARE_RENDER==='1'?['--enable-unsafe-swiftshader']:['--enable-gpu','--use-angle=d3d11','--force-high-performance-gpu']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.error(e))
await p.goto(require('url').pathToFileURL(path.resolve('scale.html')).href)
await p.waitForFunction(()=>window.capture&&document.querySelector('#frame').innerText)
console.log(await p.evaluate(()=>{const gl=document.createElement('canvas').getContext('webgl2');return gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)}))
const jobs=JSON.parse(fs.readFileSync(path.join(__dirname,'manifest.json')))
for(let i=+process.argv[2];i<jobs.length;i+=+process.argv[3]){
 let c=jobs[i],f=process.env.PROBE?'scale/probe':'scale/'+c.seed
 if(fs.existsSync(f+'.json')||fs.existsSync(f+'.npz'))continue
 const chunk=await p.evaluate(c=>{
 window.cfg=c;window.black=c.black
 let out=[]
 for(let j=c.start;j<c.start+100;j+=4){
 let [pose,img]=window.capture(String(c.id),j,c.wear,c.theta,c.distance,c.sleeve,c.pants)
 out.push([j,pose,img])
 }
 return out
 },c)
 fs.writeFileSync(f+'.tmp',JSON.stringify(chunk));fs.renameSync(f+'.tmp',f+'.json')
 if(process.env.PROBE)break
 if(i%20<2)console.log(i,c.seed)
}
}finally{await b.close()}
})()

