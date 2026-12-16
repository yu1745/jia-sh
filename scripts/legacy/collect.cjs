const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})
await p.goto(require('url').pathToFileURL(require('path').resolve('collect.html')).href)
await p.waitForTimeout(1200)




await p.waitForFunction(()=>window.capture&&document.querySelector('#frame').innerText)
for(let [id,count] of [['1',6251],['3',8946],['12',8196]]){
const a=await p.evaluate(([id,count])=>Array.from({length:count},(_,i)=>window.capture(id,i,'01')),[id,count])
require('fs').writeFileSync('joints_'+id+'.bin',Buffer.from(new Float32Array(a.flat()).buffer));console.log(id,a.length)
}
}finally{await b.close()}
})()

