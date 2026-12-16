const {chromium}=require('playwright'),fs=require('fs')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
 const tabs=await Promise.all([0,1,2].map(async()=>{let p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
 await p.goto(require('url').pathToFileURL(require('path').resolve('test15.html')).href)
 await p.waitForFunction(()=>window.capture&&document.querySelector('#frame').innerText)
 await p.evaluate(()=>window.capture('15',300,'01',0,9));return p}))
 let results=[]
 for (let [n,batch] of [[1,1],[1,8],[3,8],[3,8],[1,8],[1,1]]){
 let t=performance.now(),bytes=0
 await Promise.all(tabs.slice(0,n).map(async(p,k)=>{
  for(let i=0;i<96/n;i+=batch){
    const chunk=await p.evaluate(([j,size])=>Array.from({length:size},(_,u)=>window.capture('15',j+u,'01',0,9)),[300+96*k/n+i,batch])
    for(const [pose,img] of chunk)bytes+=Buffer.from(img,'base64').length
  }
 }))
 let item={workers:n,batch,frames:96,fps:96000/(performance.now()-t),bytes};console.log(item);results.push(item)
 }
 fs.writeFileSync('../outputs/training/render_bench.json',JSON.stringify(results,null,2))
}finally{await b.close()}
})()
