const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})
await p.goto(require('url').pathToFileURL(require('path').resolve('../outputs/fixed.html')).href)

await p.waitForFunction(()=>window.ready)
const fs=require('fs');fs.mkdirSync('fixedframes',{recursive:true})
for(let j=0;j<180;j++){
 const buf=await p.evaluate(f=>{seek(f);return document.querySelector('canvas').toDataURL('image/jpeg',.965).split(',')[1]},j)
 fs.writeFileSync('fixedframes/'+String(j).padStart(3,'0')+'.jpg',Buffer.from(buf,'base64'))
}
await p.selectOption('#version','pose');await p.evaluate(()=>seek(120));await p.selectOption('#version','old');await p.selectOption('#version','new')
for(let id of [420,3330,6780,1,3,12]){
 await p.selectOption('#clip',String(id));await p.waitForFunction(k=>document.querySelector('#clip').value==k&&document.querySelector('#time').value.startsWith('0.00'),id)
 await p.click('#next');console.log(id,await p.locator('#time').innerText())
}
}finally{await b.close()}
})()
