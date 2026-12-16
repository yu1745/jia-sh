const fs=require('fs'),path=require('path'),{chromium}=require(path.resolve('node_modules/playwright'))
const [url,mode,count,list]=process.argv.slice(2)
const jobs=JSON.parse(fs.readFileSync(list))
const raw=new Map()
function load(c){
 if(!raw.has(c.id))raw.set(c.id,fs.readFileSync('scale10k/'+c.id+'.raw'))
 const buf=Buffer.from(raw.get(c.id).subarray(c.start*348,(c.start+100)*348))
 if(buf.length!==34800)throw Error('short motion')
 const a=new Float32Array(buf.buffer,buf.byteOffset,8700)
 for(let t=0;t<100;t++)for(const k of [10,53,80])for(let q=0;q<3;q++)a[t*87+k+q]-=c.delta[q]/.105
 return [c,fs.readFileSync('rgb/portrait'+c.bgseed+'_bg.png').toString('base64'),buf.toString('base64')]
}
;(async()=>{
 const b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-gpu','--use-angle=d3d11','--force-high-performance-gpu','--disable-background-timer-throttling','--disable-renderer-backgrounding']})
 try {
 let workers=Number(count),cursor=0
 const pages=await Promise.all(Array.from({length:workers},async(_,id)=>{
   const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
   p.on('pageerror',e=>console.error(e));await p.goto(url)
   await p.waitForFunction(()=>window.capture&&document.querySelector('#frame').innerText)
   const gpu=await p.evaluate(()=>window.gpuName())
   if(!/NVIDIA/.test(gpu)||/SwiftShader/.test(gpu))throw Error(gpu)
   return p
 }))
 async function run(p,i){
  let [perf,png]=await p.evaluate(async ([c,bg,raw,i,mode])=>{
    window.rawBlock=raw;c.start=0;c.id=i
    window.cfg=c;window.black=c.black
    const im=new Image(); im.src='data:image/png;base64,'+bg;await im.decode();window.back=im
    let out,st=performance.now()
    for(let j=0;j<100;j++)out=window.capture(String(i),j,c.wear,c.theta,c.distance,c.sleeve,c.pants)
    const end=performance.now()
    if(mode==='png')return [[window.drawDone-st,end-window.drawDone,0],out]
    if(i>=0){
      const res=await fetch(location.href+'/'+i,{method:'POST',body:out})
      if(!res.ok)throw Error('shard writer '+res.status)
    }
    return [[window.drawDone-st,end-window.drawDone,performance.now()-end],null]
  },[...load(jobs[Math.max(0,i)]),i,mode])
  if(png&&i>=0)fs.writeFileSync('spatial26/ref'+i+'.png',Buffer.from(png,'base64'))
  return perf
 }
 await Promise.all(pages.map(async p=>{await run(p,-1);await run(p,-2)}))
 let times=[],t=Date.now()
 await Promise.all(pages.map(async p=>{
   while(cursor<jobs.length){let i=cursor++;times.push(await run(p,i))}
 }))
 const ms=Date.now()-t
 console.log(JSON.stringify({mode,workers,windows:times.length,ms,fps:times.length*100000/ms,draw_read_transfer_ms:[0,1,2].map(k=>times.reduce((a,x)=>a+x[k],0)/times.length)}))
 } finally {await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
