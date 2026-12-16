from pathlib import Path
import os,json,time,subprocess
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';os.chdir(W);P=W/'scale10k'
def worker():
    js=Path('portrait_gpu.js').read_text(encoding='utf-8-sig').replace('decode(CLIPS[id])','decode(window.rawBlock)')
    assert 'decode(window.rawBlock)' in js
    (P/'scene.js').write_text(js.replace("from './stressgarment.js'","from '../stressgarment.js'"))
    s=Path('token_scale/build.cjs').read_text().replace('portrait_gpu.js','scale10k/scene.js').replace('token_scale/page.html','scale10k/page.html')
    (P/'build.cjs').write_text(s)
    s=Path('token_scale/worker.cjs').read_text().replace('token_scale/page.html','scale10k/page.html').replace('token_scale/candidate.json','scale10k/plan.json').replace("'token_scale/'","'scale10k/'")
    s=s.replace("const png=await p.evaluate(async ([c,bg])=>{","""if(fs.existsSync('scale10k/ready.json'))break
 const buf=Buffer.alloc(100*87*4)
 const fd=fs.openSync('scale10k/'+c.id+'.raw','r')
 try {if(fs.readSync(fd,buf,0,buf.length,c.start*87*4)!==buf.length)throw Error('short motion')}finally{fs.closeSync(fd)}
 const a=new Float32Array(buf.buffer,buf.byteOffset,8700)
 for(let t=0;t<100;t++)for(const k of [10,53,80])for(let q=0;q<3;q++)a[t*87+k+q]-=c.delta[q]/.105
 const png=await p.evaluate(async ([c,bg,raw])=>{
 window.rawBlock=raw;c.start=0;c.id=c.seed""").replace("c.bgseed+'_bg.png').toString('base64')])","c.bgseed+'_bg.png').toString('base64'),buf.toString('base64')])")
    assert 'buf.toString' in s
    (P/'worker.cjs').write_text(s)
    subprocess.run(['node','scale10k/build.cjs'],check=True)
    for i in range(4):
        if not subprocess.call(['node','scale10k/worker.cjs','portrait']):return
        time.sleep(3)
    raise RuntimeError('renderer failed')
if __name__=='__main__':
    if not (P/'plan.json').exists():subprocess.run([os.sys.executable,'-u',str(H/'prepare.py')],check=True)
    worker()
