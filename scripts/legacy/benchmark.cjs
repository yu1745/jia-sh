const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})
await p.goto(require('url').pathToFileURL(require('path').resolve('measure.html')).href)
await p.waitForTimeout(1200)


let rows=await p.evaluate(()=>window.measure())
console.log([3,4,5].map(k=>rows.reduce((s,r)=>s+r[k]/r[2]-1,0)/rows.length))
require('fs').writeFileSync('../outputs/clothing_masks.csv','clip,frame,base_px,tee_px,loose_px,dress_px\n'+rows.map(r=>r.join(',')).join('\n'))
}finally{await b.close()}
})()
