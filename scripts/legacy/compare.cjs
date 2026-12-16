const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})

await p.setViewportSize({width:1280,height:485})
await p.goto(require('url').pathToFileURL(require('path').resolve('compare.html')).href)
await p.screenshot({path:'../outputs/clothing.png'})
}finally{await b.close()}
})()
