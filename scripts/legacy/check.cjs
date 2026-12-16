const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})
await p.goto(require('url').pathToFileURL(require('path').resolve('../outputs/viewer.html')).href)
await p.waitForTimeout(1200)
console.log(await p.locator('body').innerText())
await p.screenshot({path:'test.png'})
for(let num of ['1','3','12']){
await p.selectOption('#clip',num)
await p.locator('#track').click({position:{x:242,y:18}})
await p.keyboard.press('ArrowRight')
console.log(await p.locator('#frame').innerText())
await p.locator('#stage').screenshot({path:num+'.png'})
}
await p.click('#play'); await p.waitForTimeout(850);await p.click('#play');console.log(await p.locator('#frame').innerText())
}finally{await b.close()}
})()
