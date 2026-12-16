const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>console.error(m.text().slice(0,200)))
await p.goto(require('url').pathToFileURL(require('path').resolve('angles.html')).href)

await p.waitForFunction(()=>window.capture&&document.querySelector('#frame').innerText)
const fs=require('fs')
for(const [id,n] of [['1',6251],['3',8946]]){
 for(let f=0;f<n;f+=200){
 const chunk=await p.evaluate(([id,start,n])=>{
 let out=[]
 for(let j=start;j<Math.min(n,start+200);j+=4){
 let [pose,img]=window.capture(id,j,'01',((Math.floor(j/200)*137.508+(id==='1'?73:213))%360)*Math.PI/180)
 out.push([j,pose,img])
 }
 return out
 },[id,f,n])
 process.stdout.write(JSON.stringify([id,chunk])+'\n')
 }
}
}finally{await b.close()}
})()

