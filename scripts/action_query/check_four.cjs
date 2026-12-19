const {chromium}=require('../../work/node_modules/playwright');
const path=require('path'), {pathToFileURL}=require('url');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true});
 try {
  const page=await browser.newPage({viewport:{width:1150,height:800}});
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  const version=process.argv.includes('--roll')?'roll':process.argv.includes('--knee')?'knee':process.argv.includes('--natural')?'natural':'v3';
  await page.goto(pathToFileURL(path.resolve(__dirname,'../../artifacts/action_query',version,version==='knee'?'overlay_debug.html':'real_review.html')).href);
  const ready=async(key,t)=>page.waitForFunction(([k,time])=>{
   const v=document.querySelector('video');
   return v.currentSrc.endsWith('/'+k+'.mp4') && v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-time)<0.05;
  },[key,t],{timeout:8000});
  if(version==='knee'){
   await ready('full2',20.32);
   const label=()=>page.locator('canvas').getAttribute('aria-label');
   const initial=await label();
   for(const name of ['V4','C','off','side','view','mix']){
    await page.selectOption('#rollsource',name);
    const now=await label();
    if(now.split('侧倾')[0]!==initial.split('侧倾')[0]||now.includes('NaN')||(name==='V4'&&now===initial))throw Error('Incorrect roll switch '+name);
   }
   const hip=page.locator('section span').first();
   if(await page.inputValue('#model')!=='global4'||await page.locator('#gate').isVisible())throw Error('Incorrect default model');
   const newHip=await hip.textContent();
   await page.selectOption('#model','legacy');
   if(await hip.textContent()!=='0.00')throw Error('Step incorrectly retained');
   await page.uncheck('#gate');
   if(Number(await hip.textContent())<.7)throw Error('Unfiltered hip not restored');
   await page.check('#gate');
   await page.selectOption('#model','global4');
   if(await hip.textContent()!==newHip)throw Error('Model switch changed time or values');
   await page.locator('main').screenshot({path:'cache/action_query/knee_axes.png'});
   await page.selectOption('#src','red');await ready('red',0);
   await page.getByText('29.03 s',{exact:true}).click();
  }
  await ready('red',29.03);
  if(version==='roll'){
   const label=()=>page.locator('canvas').getAttribute('aria-label');
   const a=await label();
   await page.selectOption('#rollsource','V4');
   const b=await label();
   if(a===b||a.split('侧倾')[0]!==b.split('侧倾')[0])throw Error('Roll selection');
   await page.selectOption('#rollsource','B');
   if(await label()===b)throw Error('Missing B prediction');
   await page.selectOption('#rollsource','C');
  }
  for(const key of ['red','portrait','full1','full2','real','korean','black']){
   if(key==='portrait')await page.getByText('同时间竖裁').click();
   else if(key!=='red')await page.selectOption('#src',key);
   await ready(key,['red','portrait'].includes(key)?29.03:0);
   const fields=await page.locator('section span,section small').allTextContents();
   if(version==='knee'){
    const lines=require('fs').readFileSync(path.resolve(__dirname,'../../artifacts/action_query/unified8',key+'.csv'),'utf8').trim().split(/\r?\n/).slice(1);
    const time=await page.locator('video').evaluate(v=>v.currentTime);
    // Audio can outlast the video stream (black.mp4).
    const file=path.resolve(__dirname,'../../artifacts/action_query',key==='portrait'?'v3':'v2',key+'.mp4');
    const duration=Number(require('child_process').execFileSync('ffprobe',['-v','error','-select_streams','v:0','-show_entries','stream=duration','-of','csv=p=0',file],{windowsHide:true}).toString().trim());
    if(!Number.isFinite(duration)||Math.abs(lines.length/30-duration)>.04)throw Error(key+' duration mismatch');
    const expected=lines[Math.round(time*30)].split(',').slice(1,4);
    if(expected.some((s,i)=>Math.abs(+s-Number(fields[i*2]))>.0051))throw Error(key+' timestamp mismatch');
   }
   if(fields.length!==(version==='knee'?6:8)||fields.some(s=>!s||!Number.isFinite(+s)))throw Error('Missing values');
   console.log(key,fields.join(' '));
   if(!await page.locator('canvas').getAttribute('aria-label').then(s=>s.includes('偏航')&&s.includes('俯仰')&&!s.includes('NaN')))throw Error('Missing angles');
   if(['red','portrait'].includes(key)){
    await page.click('#fs');
    await page.waitForFunction(()=>document.fullscreenElement?.id==='stage',null,{timeout:3500});
    await page.waitForFunction(()=>document.querySelector('video').clientHeight>580,null,{timeout:3000});
    const ok=await page.evaluate(()=>{
     const v=document.querySelector('video').getBoundingClientRect();
     const sections=[...document.querySelectorAll(':fullscreen section')];
     return sections.length===(document.querySelector('#model')?3:4) && sections.every((s,i)=>{
      const rect=s.getBoundingClientRect(),fill=s.querySelector('b').getBoundingClientRect();
      const track=s.querySelector('i').getBoundingClientRect();
      const ratio=i===0||i===3?fill.width/track.width:fill.height/track.height;
      const value=Number(s.querySelector('span').textContent);
      return rect.left>=v.left && rect.right<=v.right && rect.top>=v.top && rect.bottom<=v.bottom &&
       (value===0||(fill.width>0&&fill.height>0)) && Math.abs(ratio-value)<.01;
     });
    });
    if(!ok)throw Error('Missing or misplaced fullscreen fill');
    if(!await page.locator(':fullscreen canvas').isVisible())throw Error('Missing axes overlay');
    await page.screenshot({path:'cache/action_query/'+version+'_'+key+'_full.png'});
    await page.click('#fs');
    await page.waitForFunction(()=>!document.fullscreenElement);
   }
   await page.locator('main').screenshot({path:'cache/action_query/'+version+'_'+key+'.jpg'});
   if(key!=='red'){
    const last=page.locator('#jump button').last();
    const t=parseFloat(await last.textContent());
    await last.click();await ready(key,t);
   }
  }
  await page.locator('#toggles input').first().uncheck();
  for(const name of ['偏航','俯仰'])await page.getByText(name,{exact:true}).locator('input').uncheck();
  if(!await page.locator('canvas').isVisible())throw Error('Roll hidden with axes');
  await page.getByText('胯部侧倾',{exact:true}).locator('input').uncheck();
  if(await page.locator('canvas').isVisible())throw Error('Orientation toggle failed');
  if(await page.locator('section').first().isVisible())throw Error('Toggle failed');
  if(errors.length)throw Error(errors.join('\n'));
 }finally{await browser.close()}
})();
