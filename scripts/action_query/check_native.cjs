const {chromium}=require('../../work/node_modules/playwright');
const path=require('path'), {pathToFileURL}=require('url'), {execFileSync}=require('child_process');
const root=path.resolve(__dirname,'../../artifacts/action_query/knee');
const probe=file=>JSON.parse(execFileSync('ffprobe',['-v','error','-show_entries','stream=codec_type,nb_frames,duration,width,height','-of','json',file],{windowsHide:true})).streams;
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1200,height:800}});
  for(const entry of ['real_review.html','interactive.html']){
  await page.goto(pathToFileURL(path.join(root,entry)).href);
  if(await page.locator('#mode,#fs,canvas,aside,video[controlslist],option[value=red],option[value=black]').count())throw Error('Legacy controls');
  for(const key of ['korean','real','full2','full1','portrait']){
   const file=key+'.mp4';
   const old=probe(path.join(root,'..',key==='portrait'?'v3':'v2',file)),now=probe(path.join(root,'native_roll8',file));
   for(const a of old){
    const b=now.find(s=>s.codec_type===a.codec_type);
    if(!b||a.nb_frames!==b.nb_frames||Math.abs(+a.duration-b.duration)>.04||a.width!==b.width||a.height!==b.height)throw Error(key+' stream mismatch');
   }
   await page.selectOption('#src',key);
   await page.waitForFunction(k=>{const v=document.querySelector('video');return v.controls&&v.currentSrc.endsWith('/native_roll8/'+k+'.mp4')&&v.readyState>=2&&!v.error},key);
   const button=page.locator('footer button').last(),t=parseFloat(await button.textContent());
   await button.click();
   await page.waitForFunction(t=>{const v=document.querySelector('video');return !v.seeking&&Math.abs(v.currentTime-t)<.03},t);
   if(key==='korean'||key==='portrait'){
    await page.locator('video').evaluate(v=>v.requestFullscreen());
    await page.waitForFunction(()=>document.fullscreenElement?.tagName==='VIDEO');
    await page.evaluate(()=>document.exitFullscreen());
   }
   console.log(key,now[0].nb_frames,'ok');
  }
  }
 }finally{await browser.close()}
})();
