const {chromium}=require('../../work/node_modules/playwright');
const {pathToFileURL}=require('url'),path=require('path'),fs=require('fs');
(async()=>{
const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
try {
const p=await browser.newPage({viewport:{width:1080,height:800}}),errors=[];
p.on('pageerror',err=>errors.push(String(err)))
await p.goto(pathToFileURL(path.resolve(__dirname,process.argv[2]||'restart/review.html')).href);
await p.waitForFunction(()=>document.querySelector('video').readyState>=2,null,{timeout:7000})
await p.click('#next')
console.log(await p.locator('#current').textContent())
if(await p.isEnabled('#sgn')){await p.click('#sgn');await p.click('#amp')}
await p.click('#list button:nth-child(3)')
await p.waitForFunction(()=>document.querySelector('video').readyState>=2)
await p.click('#chart');await p.waitForTimeout(300)
const old=await p.locator('#current').textContent()
for (const value of ['1','2','0']){
 await p.selectOption('#look',value)
 await p.waitForFunction(()=>document.querySelector('video').readyState>=2 && !document.querySelector('video').seeking)
 if(await p.locator('#current').textContent()!==old)throw Error('Frame changed across appearances')
}
await p.screenshot({path:'cache/v4_waist/page.png'})
await p.click('#play');await p.waitForTimeout(450);await p.click('#play');
console.log(await p.locator('#current').textContent(),await p.locator('#model').inputValue(),errors)
await p.setViewportSize({width:390,height:844})
console.log('mobile widths',await p.evaluate(()=>[innerWidth,document.documentElement.scrollWidth]))
if(errors.length)process.exitCode=1
} finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
