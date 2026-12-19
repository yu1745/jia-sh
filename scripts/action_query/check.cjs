const {chromium}=require('../../work/node_modules/playwright');
const {pathToFileURL}=require('url'),path=require('path');
(async()=>{
 const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu']})
 try {
  const page=await browser.newPage({viewport:{width:1070,height:680}})
  const errors=[]
  page.on('pageerror',err=>errors.push(String(err)))
  const large=process.argv.includes('--large')
  await page.goto(pathToFileURL(path.resolve(__dirname,'../../artifacts/action_query/',large?'v2':'v1','review.html')).href)
  for(const g of ['0','5']){
   await page.selectOption('#group',g)
   for(let j=0;j<5;j++){
    await page.locator('nav button').nth(j).click()
    await page.waitForFunction(()=>document.querySelector('video').currentTime>0.1,null,{timeout:5000})
    for(const k of await page.locator('#model option').evaluateAll(nodes=>nodes.map(el=>el.value))){
     await page.selectOption('#model',k)
     if(Number(await page.locator('tr.sel td').last().textContent())<.31)throw Error('wrong intervention')
    }
   }
  }
  await page.click('#play')
  await page.screenshot({path:'cache/action_query/v1/preview.png'})
  await page.setViewportSize({width:390,height:844})
  if(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth))throw Error('overflow')
  if(errors.length)throw Error(errors.join())
  console.log('10 clips OK',await page.locator('#model option').count())
 }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
