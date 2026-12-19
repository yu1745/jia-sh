const {chromium}=require('../../work/node_modules/playwright');
const path=require('path'), {pathToFileURL}=require('url'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'../../artifacts/action_query');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 const errors=[];
 try{
  const p=await browser.newPage({viewport:{width:1160,height:840}});
  p.setDefaultTimeout(7500);
  p.on('pageerror',e=>errors.push(e.message));
  const ready=(key,mode,t)=>p.waitForFunction(([key,mode,t])=>{
   const v=document.querySelector('video');
   return v.currentSrc.endsWith('/'+mode+'/'+key+'.mp4') && v.controls &&
     !v.error && !v.seeking && v.readyState>=2 && Math.abs(v.currentTime-t)<.045;
  },[key,mode,t]);
  await p.goto(pathToFileURL(path.join(root,'dance/index.html')).href);
  await p.getByRole('link',{name:'真人回放'}).click();
  await ready('korean','native_grid5',0);
  await p.selectOption('#rate','.5');
  for(const key of ['korean','black','real','portrait','full1','full2']){
   await p.selectOption('#src',key);
   await ready(key,'native_grid5',0);
   assert.equal(await p.locator('#originalBlack').isVisible(),key==='black');
   const button=p.locator('#peak'),time=parseFloat((await button.textContent()).split(' ')[1]);
   await button.click();
   await ready(key,'native_grid5',time);
   if(key==='korean'){
    await p.waitForFunction(()=>document.querySelector('video').readyState>=4);
    await p.screenshot({path:path.join(root,'knee/native_grid5/player.png')});
   }
   for(const mode of ['real_dance','native_roll8','native_dance',...(key==='black'?['native_focus']:[]),'native_grid5']){
    await p.selectOption('#mode',mode);
    await ready(key,mode,time);
    const v=p.locator('video');
    assert.equal(await v.evaluate(v=>v.playbackRate),.5);
    assert.equal(await p.locator('#file').evaluate(a=>a.href),await v.evaluate(v=>v.currentSrc));
    await v.evaluate(v=>v.requestFullscreen());
    await p.waitForFunction(()=>document.fullscreenElement?.tagName==='VIDEO');
    await p.evaluate(()=>document.exitFullscreen());
   }
   console.log(key,'synced at',time,'in all modes');
  }
  await p.setViewportSize({width:390,height:844});
  await p.goto(pathToFileURL(path.join(root,'knee/real_review.html')).href+'?clip=black&t=79');
  await ready('black','native_grid5',79);
  await p.selectOption('#mode','native_focus');
  await ready('black','native_focus',79);
  await p.locator('#hip79').click();
  await ready('black','native_focus',79);
  await p.screenshot({path:path.join(root,'knee/native_grid5/black_mobile.png')});
  assert.equal(await p.locator('#src').inputValue(),'black');
  assert(await p.locator('video').evaluate(v=>v.videoWidth===852&&v.videoHeight===480&&v.clientWidth<=innerWidth));
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.goto(pathToFileURL(path.join(root,'knee/real_review.html')).href+'?clip=real&view=roll&t=17.57');
  await ready('real','real_dance',17.57);
  await p.waitForFunction(()=>document.querySelector('video').readyState>=4);
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await p.screenshot({path:path.join(root,'knee/native_grid5/mobile.png')});
  await p.locator('video').evaluate(v=>{v.muted=true;return v.play()});
  await p.waitForFunction(()=>document.querySelector('video').currentTime>17.72);
  await p.selectOption('#mode','native_dance');
  await p.waitForFunction(()=>{const v=document.querySelector('video');return !v.paused&&v.currentTime>17.8&&v.currentSrc.includes('native_dance')});
  await p.getByRole('link',{name:'五项测试结果'}).click();
  await p.waitForURL('**/grid5/report.html');
  assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert((await p.locator('#values').textContent()).includes('8.55°'));
  await p.locator('#yaw').click();
  assert((await p.locator('#values').textContent()).includes('84.15°'));
  await p.locator('#frame').press('ArrowRight');
  assert.equal(await p.locator('#time').textContent(),'79.03 s');
  await p.locator('#frame').press('ArrowLeft');
  await p.locator('#pitch').click();
  await p.setViewportSize({width:1120,height:920});
  await p.screenshot({path:path.join(root,'grid5/results.png'),fullPage:true});
  await p.getByRole('link',{name:'竖裁回放'}).click();
  await ready('black','native_focus',79);
  await p.selectOption('#src','korean');
  await ready('korean','native_grid5',0);
  assert.deepEqual(errors,[]);
  console.log('Playback, full screen, rate, direct links and mobile width OK');
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
