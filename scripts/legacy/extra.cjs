const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})
await p.goto(require('url').pathToFileURL(require('path').resolve('capture.html')).href)
await p.waitForTimeout(1200)



const fs=require('fs');fs.mkdirSync('extra_rgb',{recursive:true})
for(const [id,start] of [['12',420],['12',3330],['12',6780]]){
 let rows=[]
 for(let f=start;f<start+180;f++){
  const [pose,img]=await p.evaluate(args=>window.capture(...args),[id,f,'01'])
  rows.push([f,...pose]);fs.writeFileSync('extra_rgb/'+id+'_'+f+'.jpg',Buffer.from(img,'base64'))
 }
 fs.writeFileSync('extra_rgb/'+start+'.json',JSON.stringify(rows));console.log(id,rows.length)
}
}finally{await b.close()}
})()

