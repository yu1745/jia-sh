const {chromium}=require('playwright'),fs=require('fs')
;(async()=>{
let b=await chromium.launch({executablePath:process.env.LOCALAPPDATA+'/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe',args:['--enable-unsafe-swiftshader']})
try{
 fs.mkdirSync('fovtrain',{recursive:true})
 let jobs=[]
 for(const k of [1,3,4,5,6,7,8,9,10]){
 const n=JSON.parse(fs.readFileSync('../outputs/labels/'+k+'.json')).frames
 for(let j=0;j<8;j++){
    const f=Math.floor((n-110)*(j+.3)/8)
    const theta=j%2?((j*137.508+k*71)%360)*Math.PI/180:0
    const bottom=[560,507,462,436,410][(j+2*k)%5]
    jobs.push({k,j,f,theta,bottom,wear:['01','07','08'][(j+k)%3]})
 }}
 await Promise.all([0,1,2].map(async()=>{
 let p=await b.newPage({viewport:{width:1200,height:800},reducedMotion:'reduce'})
 await p.goto(require('url').pathToFileURL(require('path').resolve('fullmulti.html')).href)
 await p.waitForFunction(()=>window.capture&&document.querySelector('#frame').innerText)
 while(jobs.length){
 let job=jobs.shift(),out='fovtrain/'+job.k+'_'+job.j
 if(fs.existsSync(out+'.json'))continue
 const chunk=await p.evaluate(({k,f,theta,wear})=>Array.from({length:25},(_,j)=>window.capture(String(k),f+4*j,wear,theta,9)),job)
 job.gt=chunk.map(x=>x[0])
 for(let i=0;i<chunk.length;i++)fs.writeFileSync(out+'_'+i+'.jpg',Buffer.from(chunk[i][1],'base64'))
 fs.writeFileSync(out+'.json',JSON.stringify(job))
 }
 }))
}finally{await b.close()}
})()
