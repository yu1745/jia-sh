const {chromium}=require('../../work/node_modules/playwright')
const assert=require('node:assert/strict'),path=require('node:path')
const {pathToFileURL}=require('node:url')
const indoor=process.argv.includes('--indoor')
;(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true})
 try{
  const p=await b.newPage({viewport:{width:1440,height:900}})
  p.setDefaultTimeout(6000)
  const errors=[]
  p.on('pageerror',e=>errors.push(String(e)))
  p.on('request',req=>{if(/^https?:/.test(req.url()))errors.push(req.url())})
  await p.goto(pathToFileURL(path.resolve(__dirname,indoor?'indoor.html':'scale.html')).href+'#hip')
  const main=p.getByLabel('主数据',{exact:true}),other=p.getByLabel('对照数据',{exact:true})
  await p.waitForSelector('.reading')
  assert.equal(await main.inputValue(),indoor?'室内纯动作':'纯动作 L')
  assert.equal(await other.inputValue(),'C40 纯动作')
  for(const id of ['hip','first','second','occlusion','wide']){
    await p.locator('.clip').filter({has:p.locator('img[src$="/'+id+'.jpg"]')}).click()
    await p.waitForSelector('.reading')
    await p.keyboard.press('Shift+ArrowRight')
    await p.waitForFunction(()=>parseInt(document.querySelector('.frame').innerText)===31&&!document.querySelector('video').seeking)
    for(const label of (indoor?['室内纯动作']:['纯动作 M','纯动作 L'])){
     await main.selectOption({label})
     assert.equal(await p.locator('[role=checkbox]').count(),32)
     const expected=await p.evaluate(([id,label])=>[label,'C40 纯动作'].map(k=>{
       const x=window.c40.data[id][k][30][13]
       return (x>=0?'+':'')+x.toFixed(2)
     }),[id,label])
     assert.deepEqual(await p.locator('.reading').first().locator('b').allTextContents(),expected)
    }
  }
  await p.setViewportSize({width:390,height:844})
  assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
  assert.deepEqual(errors,[])
  console.log('PASS 5 full videos with',indoor?'indoor versus curtain':'L/M versus S','and 32 action channels')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
