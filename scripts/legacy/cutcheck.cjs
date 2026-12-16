const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})
await p.goto(require('url').pathToFileURL(require('path').resolve('../outputs/viewer.html')).href)
await p.waitForTimeout(1200)

await p.selectOption('#clip','1')
for(let j of [1399,3128]){
 await p.evaluate(f=>{let el=document.querySelector('#track');el.onpointermove;let rect=el.getBoundingClientRect();el.hasPointerCapture=()=>true;el.onpointermove({clientX:rect.left+(f/6250)*rect.width})},j)
let labels=await p.locator('#metrics').innerText()
for(const m of ['01','07','08']){
 await p.selectOption('#wear',m)
 await p.selectOption('#sleeve','.087')
 await p.selectOption('#pants','.665')
 if(labels!==await p.locator('#metrics').innerText())throw Error('label mismatch')
 const r=await p.locator('#stage').boundingBox()
 await p.screenshot({path:'cut'+m+j+'.png',clip:{...r,width:r.width/2}})
}
}
}finally{await b.close()}
})()
