const fs=require('fs'),path=require('path'),{chromium}=require(path.resolve('node_modules/playwright'))
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-gpu','--use-angle=d3d11','--force-high-performance-gpu']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.error(e))
await p.goto(require('url').pathToFileURL(path.resolve('scale10k/page.html')).href)
await p.waitForFunction(()=>window.capture&&document.querySelector('#frame').innerText)
const gpu=await p.evaluate(()=>window.gpuName())
console.log(gpu)
if(!/NVIDIA/.test(gpu)||/SwiftShader/.test(gpu))throw Error('GPU required')
const mode=process.argv[2]||'near'
const jobs=JSON.parse(fs.readFileSync(path.resolve('scale10k/plan.json')))
let start=Date.now()
for(const [i,c] of jobs.entries()){
  if(mode==='shift'&&!c.shift)continue
 if(mode!=='shift')delete c.shift
 if(mode==='far')Object.assign(c,JSON.parse(fs.readFileSync(path.resolve(path.dirname(process.argv[1]),'../../outputs/vision_scale/manifest.json')))[i])
 const f='scale10k/'+c.seed
 if(fs.existsSync(f+'.png'))continue
 if(fs.existsSync('scale10k/ready.json'))break
 const buf=Buffer.alloc(100*87*4)
 const fd=fs.openSync('scale10k/'+c.id+'.raw','r')
 try {if(fs.readSync(fd,buf,0,buf.length,c.start*87*4)!==buf.length)throw Error('short motion')}finally{fs.closeSync(fd)}
 const a=new Float32Array(buf.buffer,buf.byteOffset,8700)
 for(let t=0;t<100;t++)for(const k of [10,53,80])for(let q=0;q<3;q++)a[t*87+k+q]-=c.delta[q]/.105
 const png=await p.evaluate(async ([c,bg,raw])=>{
 window.rawBlock=raw;c.start=0;c.id=c.seed
 window.cfg=c;window.black=c.black
 const im=new Image(); im.src='data:image/png;base64,'+bg;await im.decode();window.back=im
 let out
 for(let j=c.start;j<c.start+100;j++)out=window.capture(String(c.id),j,c.wear,c.theta,c.distance,c.sleeve,c.pants)
 return out
 },[c,fs.readFileSync('rgb/'+mode+c.bgseed+'_bg.png').toString('base64'),buf.toString('base64')])
 fs.writeFileSync(f+'.tmp',Buffer.from(png,'base64'));fs.renameSync(f+'.tmp',f+'.png')
 if(i%20===0||i===335)console.log(i+1,(Date.now()-start)/1000)
}
}finally{await b.close()}
})()


