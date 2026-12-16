const path=require('path'),work=path.resolve(__dirname,'../../work')
const {chromium}=require(path.join(work,'node_modules/playwright'))
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})
await p.goto(require('url').pathToFileURL(path.join(work,'capture.html')).href)
await p.waitForFunction(()=>window.capture && document.getElementById('frame').innerText.length>0)




const fs=require('fs'),out=path.join(work,'variations')
fs.mkdirSync(out,{recursive:true})
const id=process.argv[2]||'1',start=Number(process.argv[3]||1385),count=Number(process.argv[4]||30)
if(!['1','3','12'].includes(id)||!Number.isInteger(start)||!Number.isInteger(count)||start<0||count<1)throw Error('clip start count')
const lab=fs.readFileSync(path.join(__dirname,'../labels',id+'.csv'),'utf8').trim().split(/\r?\n/)
if(start+count>lab.length-1)throw Error('outside motion')
let rows=['file,clip,person,sleeve,pants,'+lab[0]],all={}
const dest=path.join(out,id+'_'+start+'_'+count)
fs.mkdirSync(dest,{recursive:true})
for(const person of ['01','07','08']){
 for(const [sl,sleeve] of [['0','original'],['.135','short'],['.087','cap']]){
  for(const [pl,pants] of [['0','full'],['.42','cropped'],['.54','knee'],['.665','short']]){
   const tag=[person,sleeve,pants].join('_')
   fs.mkdirSync(path.join(dest,tag),{recursive:true})
   for(let f=start;f<start+count;f++){
    const [xy,img]=await p.evaluate(args=>window.capture(...args),[id,f,person,sl,pl])
    const key=person+'_'+f
    if(!xy.every(Number.isFinite)||all[key]&&JSON.stringify(xy)!==JSON.stringify(all[key]))throw Error('keypoints mismatch')
    all[key]=xy
    const name=tag+'/'+f+'.jpg'
    fs.writeFileSync(path.join(dest,name),Buffer.from(img,'base64'))
    rows.push([name,id,person,sleeve,pants,lab[f+1]].join(','))
   }
  }
 }
 console.log('completed',person,rows.length-1)
}
fs.writeFileSync(path.join(dest,'labels.csv'),rows.join('\n')+'\n')
fs.writeFileSync(path.join(dest,'pose.json'),JSON.stringify(all))
fs.copyFileSync(path.join(work,'rocket/LICENSE.md'),path.join(dest,'LICENSE.md'))
}finally{await b.close()}
})()

