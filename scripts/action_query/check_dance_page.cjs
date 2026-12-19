const {chromium}=require('../../work/node_modules/playwright');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const out=path.resolve(__dirname,'../../artifacts/action_query/dance');
const url=pathToFileURL(path.join(out,'index.html')).href;
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 const errors=[];
 try{
  const page=await browser.newPage({viewport:{width:1250,height:855}});
  page.on('pageerror',err=>errors.push(err.message));
  page.on('requestfailed',q=>{if(!q.url().endsWith('.mp4'))errors.push(q.url())});
  const snap=name=>page.screenshot({path:path.join(out,'screen_'+name+'.jpg'),quality:83,fullPage:true});
  const tab=id=>page.click('[data-go="'+id+'"]');
  const ready=async()=>{
   await page.waitForFunction(()=>window.document.querySelector('#loading').hidden,null,{timeout:3500});
   assert.equal(await page.isDisabled('#play'),false);
  };
  await page.goto(url);
  await page.waitForFunction(()=>film.readyState>=1);
  await snap('reels');
  for(const [i,n] of [800,1200,864,720].entries()){
   await page.locator('#clips button').nth(i).click();
   await page.waitForFunction(f=>film.readyState>0&&Math.abs(film.duration*30-f)<.6,n);
   await page.click('#sections button:nth-child(2)');
   await page.waitForFunction(()=>film.currentTime>3&&!film.paused&&film.readyState>=2);
   await page.evaluate(()=>film.pause());
   assert.equal(await page.locator('#sections button[aria-current=true]').count(),1);
   console.log(i,'media OK',await page.locator('#timing').textContent());
  }
  await page.click('#use');await ready();
  assert.equal(await page.locator('#lanes select').nth(0).inputValue(),'20');
  await page.click('#play');
  await page.waitForFunction(()=>+$('time').value>1060);
  await page.click('#play');
  await page.click('#retry');await ready();
  assert.match(await page.textContent('#params'),/重采样/);
  const steps=page.locator('#lanes select').nth(0);
  for(let i=0;i<21;i++){
   await steps.selectOption(String(i));await ready();
   const cmd=await page.inputValue('#cmd');
   const cell=+cmd.match(/--cell (\d+)/)[1];
   assert.equal(Math.floor(cell/(23*17)),i);
  }
  for(const [i,k] of [14,12,13].entries())await page.locator('#lanes select').nth(i).selectOption(String(k));
  await ready();await snap('deck');
  await page.click('#random');await ready();
  await tab('stats');await snap('stats');
  for(const group of ['odottemita','kpop','kpop_dev']){
   await page.selectOption('#refs',group);
   assert.equal(await page.locator('#metrics tr').count(),4);
   assert.equal(await page.locator('#bankMetrics tr').count(),4);
   console.log(await page.textContent('#interpret'));
  }
  await page.click('#toBank');await ready();
  assert.match(await page.textContent('#cell'),/入选 1 \/ 128/);
  await page.click('#chosen');await ready();
  assert.match(await page.textContent('#cell'),/入选 2 \/ 128/);
  for(const href of await page.locator('a').evaluateAll(nodes=>nodes.map(a=>a.href))){
   assert(href.startsWith('file:///') && require('node:fs').existsSync(new URL(href)),href);
  }
  for(const width of [390,320,768,1024]){
   await page.setViewportSize({width,height:830});
   for(const id of ['reels','stats','deck']){
    await tab(id);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),id+' @ '+width);
    if(width===390)await snap('mobile_'+id);
   }
  }
  assert.deepEqual(errors,[]);
  console.log('21 trace bundles, playback, CLI selection, 4 videos and mobile layouts OK');
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
