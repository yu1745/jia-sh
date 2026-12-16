const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>console.error(m.text().slice(0,200)))
await p.goto(require('url').pathToFileURL(require('path').resolve('vis1.html')).href)

await p.waitForFunction(()=>window.capture&&document.querySelector('#frame').innerText)
const fs=require('fs')

const ids=[12,11,1,3,4,5,6,7,8,9,10]
for(const id of ids){
 const n=JSON.parse(fs.readFileSync('../outputs/labels/'+id+'.json')).frames
 for(let k=0;k<(id===12||id===11||id===1?8:4);k++){
 const start=Math.floor((n-180)*(k+.5)/8)
 for(let view=id===12?0:1;view<2;view++){
 const theta=false?((k*137.508+id*71)%360)*Math.PI/180:0
 const distance=false?7.8+((id*5+k*11)%24)/10:9
 const wear=view?'08':'01'
 const chunk=await p.evaluate(([id,start,theta,distance,wear])=>{
 let out=[]
 for(let j=start;j<start+100;j+=4){
 let [pose,img]=window.capture(String(id),j,wear,theta,distance,wear==='08'?'.135':'0',wear==='08'?'.54':'0')
 out.push([j,pose,img])
 }
 return out
 },[id,start,theta,distance,wear])
 process.stdout.write(JSON.stringify([id,k,view,theta,distance,wear,chunk])+'\n')
 }
 }
}
}finally{await b.close()}
})()

