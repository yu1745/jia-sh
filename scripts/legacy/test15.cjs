const {chromium}=require('playwright')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
const p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
p.on('pageerror',e=>console.log(e));p.on('console',m=>{if(m.type()!=='warning')console.log(m.text().slice(0,200))})
await p.goto(require('url').pathToFileURL(require('path').resolve('test15.html')).href)
await p.waitForTimeout(1200)



const fs=require('fs');fs.mkdirSync('test15',{recursive:true})

for(const start of [300,1500,3000,4200])for(const side of [0,1]){
 const key=start+'_'+side, rows=[]
 for(let f=start;f<start+180;f++){
  const [pose,img]=await p.evaluate(args=>window.capture(...args),['15',f,'01',side*Math.PI/2,9])
  rows.push(pose);fs.writeFileSync('test15/'+key+'_'+f+'.jpg',Buffer.from(img,'base64'))
 }
 fs.writeFileSync('test15/'+key+'.json',JSON.stringify(rows))
 require('child_process').execFileSync('ffmpeg',['-y','-loglevel','error','-framerate','30','-start_number',String(start),'-i','test15/'+key+'_%d.jpg','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','test15/'+key+'.mp4'])
 console.log(key)
}
}finally{await b.close()}
})()


