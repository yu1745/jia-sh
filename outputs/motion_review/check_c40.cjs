const {chromium}=require('../../work/node_modules/playwright')
const assert=require('node:assert/strict'),path=require('node:path')
const {pathToFileURL}=require('node:url')
;(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true})
 try{
  const p=await b.newPage({viewport:{width:1440,height:900}})
  p.setDefaultTimeout(5000)
  const errors=[]
  p.on('pageerror',e=>errors.push(String(e)))
  p.on('request',req=>{if(/^https?:/.test(req.url()))errors.push(req.url())})
  await p.goto(pathToFileURL(path.resolve(__dirname,'c40.html')).href+'#hip')
  const main=p.getByLabel('主数据',{exact:true}),other=p.getByLabel('对照数据',{exact:true})
  const wait=()=>p.waitForSelector('.reading')
  const count=async n=>assert.equal(await p.locator('[role=checkbox]').count(),n)
  async function check(id,f){
    await p.waitForFunction(f=>parseInt(document.querySelector('.frame').innerText)===f+1&&!document.querySelector('video').seeking,f)
    const expected=await p.evaluate(([id,f])=>['V6 C40','C40 去六轴'].map(k=>{
      const x=window.c40.data[id][k][f][13]
      return (x>=0?'+':'')+x.toFixed(2)
    }),[id,f])
    assert.deepEqual(await p.locator('.reading').first().locator('b').allTextContents(),expected)
    assert.equal(await p.locator('video').evaluate(v=>Math.floor(v.currentTime*30)),f)
  }
  await wait()
  assert.equal(await main.inputValue(),'V6 C40')
  assert.equal(await other.inputValue(),'C40 去六轴')
  await count(33)
  for(const id of ['first','second','occlusion','wide','hip']){
    await p.locator('.clip').filter({has:p.locator('img[src$="/'+id+'.jpg"]')}).click()
    await wait();await p.keyboard.press('Shift+ArrowRight');await check(id,30)
  }
  await p.locator('.marks button').filter({hasText:'放手后'}).click()
  await check('hip',330)
  await p.locator('.presets button').filter({hasText:'转身'}).click()
  await other.selectOption({label:'C40 纯动作'})
  const values=await p.locator('.reading').filter({hasText:'骨盆朝向'}).locator('b').allTextContents()
  assert.match(values[0],/°$/);assert.equal(values[1],'—')
  await main.selectOption({label:'C40 纯动作'});await count(32)
  await main.selectOption({label:'V4 预测'});await count(39)
  await main.selectOption({label:'V6 C40'});await count(33)
  await other.selectOption({label:'C40 去六轴'})
  await p.locator('.presets button').first().click()
  for(const [width,height] of [[1440,900],[390,844]]){
    await p.setViewportSize({width,height})
    await p.waitForTimeout(300)
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth))
    if(process.env.C40_SHOTS)await p.screenshot({path:path.resolve(__dirname,'../../cache/runs/semantic_v6/'+width+'.png')})
  }
  assert.deepEqual(errors,[])
  console.log('PASS five clips, two synced tracks, missing values, 32/33/39 channels, desktop and mobile')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
