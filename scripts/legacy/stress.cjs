const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})
await p.goto(require('url').pathToFileURL(require('path').resolve('stress.html')).href)
await p.waitForTimeout(1200)



const fs=require('fs');fs.mkdirSync('stress',{recursive:true})


for(const start of [300,1800,3960])for(const dark of [0,1]){
 for(let j=0;j<100;j++){
   const [normal,mask]=await p.evaluate(([f,d,j])=>{
    window.black=d;window.phase=(j-25)/50
    const a=window.capture('15',f,'01',0,9)
    return [a[1],window.occluded]
   },[start+j,dark,j])
   for(const [m,img] of [[0,normal],[1,mask]])fs.writeFileSync('stress/'+start+'_'+dark+'_'+m+'_'+j+'.jpg',Buffer.from(img,'base64'))
 }
 console.log(start,dark)
}
}finally{await b.close()}
})()


