const {chromium} = require('../../work/node_modules/playwright');
const path = require('path'), {pathToFileURL} = require('url'), {execFileSync} = require('child_process');
const root = path.resolve(__dirname,'../../artifacts/action_query/roll_scale');
const probe=file=>JSON.parse(execFileSync('ffprobe',['-v','error','-show_entries','stream=codec_type,nb_frames,duration,width,height','-of','json',file],{windowsHide:true})).streams;
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 const errors=[];
 try{
  const page=await browser.newPage({viewport:{width:1160,height:840}});
  page.on('pageerror',err=>errors.push(err.message));
  await page.goto(pathToFileURL(path.join(root,'report.html')).href);
  for(const name of ['legacy','seen','unseen']){
   await page.selectOption('#group',name);
   const count=await page.locator('#seq option').count();
   if(count!==(name==='legacy'?16:48))throw Error('Missing pairs '+name+' '+errors.join(','));
   await page.selectOption('#seq',String(count-1));
   const before=await page.locator('#plot polyline').first().getAttribute('points');
   await page.click('#reverse');
   if(before===await page.locator('#plot polyline').first().getAttribute('points'))throw Error('Paired roll did not change');
   if(await page.locator('#main tbody tr').count()!==5)throw Error('Table');
   await page.click('#next');
   console.log(name,count,'pairs');
  }
  await page.check('#lineC');
  if(await page.locator('#plot polyline').count()!==4)throw Error('Toggle');
  await page.check('#cross');
  if(await page.locator('#seq option').count()!==64||await page.locator('#plot polyline').count()!==5)throw Error('Unseen primitive traces');
  await page.selectOption('#seq','63');
  await page.click('#reverse');
  if(await page.locator('#adapt tbody tr').count()!==5)throw Error('Adaptation results');
  await page.setViewportSize({width:390,height:844});
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('Mobile overflow');
  if(await page.evaluate(()=>/NaN|undefined/.test(document.body.innerText)))throw Error('Metrics');
  await page.setViewportSize({width:1160,height:840});
  await page.evaluate(()=>window.scrollTo(0,0));
  await page.screenshot({path:path.join(root,'report-preview.png')});
  if(!process.argv.includes('--no-video')){
   for(const variant of ['real_dance','real_mix','real'])for(const k of ['korean','portrait','full1','full2','real','black']){
    await page.selectOption('#version',variant);
    const file=k+'.mp4';
    const old=probe(path.join(root,'..',k==='portrait'?'v3':'v2',file)),now=probe(path.join(root,variant,file));
    for(const a of old){
     const b=now.find(s=>s.codec_type===a.codec_type);
     if(!b||a.nb_frames!==b.nb_frames||Math.abs(+a.duration-b.duration)>.04||a.width!==b.width||a.height!==b.height)throw Error(k+' stream mismatch');
    }
    await page.selectOption('#clip',k);
    await page.waitForFunction(([k,d])=>{const v=document.querySelector('video');return v.controls&&v.currentSrc.endsWith('/'+d+'/'+k+'.mp4')&&v.readyState>=1&&!v.error},[k,variant]);
    const button=page.locator('#times button').last(),t=parseFloat(await button.textContent());
    await button.click();
    await page.waitForFunction(t=>{const v=document.querySelector('video');return !v.seeking&&Math.abs(v.currentTime-t)<.04},t);
    await page.locator('video').evaluate(v=>v.requestFullscreen());
    await page.waitForFunction(()=>document.fullscreenElement?.tagName==='VIDEO');
    await page.evaluate(()=>document.exitFullscreen());
    console.log(k,now[0].nb_frames,'frames OK');
   }
  }
  if(errors.length)throw Error(errors.join(','));
 }finally{await browser.close()}
})();
