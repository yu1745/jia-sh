const {chromium}=require('../../work/node_modules/playwright');
const path=require('path'), {pathToFileURL}=require('url');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try{
  const p=await browser.newPage({viewport:{width:1150,height:800}});
  const errors=[];
  p.on('pageerror',e=>errors.push(String(e)));
  await p.goto(pathToFileURL(path.resolve(__dirname,'../../artifacts/action_query/v2/real_review.html')).href);
  const ready=async(key,t)=>p.waitForFunction(([k,time])=>{
   const v=document.querySelector('video');
   return v.currentSrc.endsWith('/'+k+'.mp4') && v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-time)<0.05;
  },[key,t],{timeout:8000});
  const options=await p.locator('#src option').evaluateAll(nodes=>nodes.map(n=>n.value));
  if(options.length!==8)throw Error('Missing video');
  for(const key of options){
   await p.selectOption('#src',key);
   await ready(key,0);
   const last=p.locator('#jump button').last();
   const t=parseFloat(await last.textContent());
   await last.click();await ready(key,t);
   const scores=await p.locator('section span').allTextContents();
   if(scores.length!==5||scores.some(s=>!s||!Number.isFinite(+s)))throw Error('Invalid scores');
   console.log(key,t,scores.join(' '));
  }
  for(const key of ['full1','real_mask','real_zoom']){
   await p.locator('#compare button').nth(['full1','real_mask','real_zoom'].indexOf(key)).click();
   await ready(key,25);
  }
  await p.locator('#toggles input').first().uncheck();
  if(await p.locator('section').first().isVisible())throw Error('Toggle failed');
  if(errors.length)throw Error(errors.join('\n'));
 }finally{await browser.close()}
})();
