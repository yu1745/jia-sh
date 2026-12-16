"""Render exact alpha for the two synchronized training views; no RGB feature extraction."""
import json,subprocess,os,cv2,numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';os.chdir(W)
F=W/'body_pretrain';F.mkdir(exist_ok=True)
configs=[json.loads((H.parent/f).read_text()) for f in ('portrait_gpu/jobs.json','visual_pretrain/second.json')]
rows=[]
for b,cs in enumerate(configs):
    for i,c in enumerate(cs[48:],48):
        assert c['id'] not in [11,12,15] and c['cut'] is None
        rows.append(dict(c,view=b,idx=i))
(F/'jobs.json').write_text(json.dumps(rows))
src=Path('portrait_gpu.js').read_text().replace('scene.background=window.lastBG','scene.background=null').replace("if(k===99)return renderer.domElement.toDataURL('image/png').split(',')[1]", """if(k===99){
  const gl=renderer.getContext(),width=1440,height=2560
  const pixels=new Uint8Array(width*height*4)
  gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,pixels)
  const data=new Uint8ClampedArray(width*height*4)
  for(let i=0;i<width*height;i++){
    const a=pixels[i*4+3]
    data[i*4]=a;data[i*4+1]=a;data[i*4+2]=a;data[i*4+3]=255
  }
  const cv=document.createElement('canvas');cv.width=width;cv.height=height
  cv.getContext('2d').putImageData(new ImageData(data,width,height),0,0)
  return cv.toDataURL('image/png').split(',')[1]
}""")
Path('bodymask.js').write_text(src,encoding='utf8')
Path('bodybuild.cjs').write_text(Path('portrait_build.cjs').read_text().replace('portrait_gpu','bodymask'))
worker=Path('portrait_worker.cjs').read_text().replace('portrait_gpu.html','bodymask.html').replace('../outputs/portrait_gpu/jobs.json','body_pretrain/jobs.json').replace("const f='portrait_gpu/'+c.seed","if(i%2!==Number(process.argv[3]))continue;const f='body_pretrain/'+c.view+'_'+c.seed")
Path('bodyworker.cjs').write_text(worker)
subprocess.run(['node','bodybuild.cjs'],check=True)
ps=[subprocess.Popen(['node','bodyworker.cjs','portrait',str(i)]) for i in [0,1]]
assert all(p.wait()==0 for p in ps)
out=np.zeros((2,336,25,24,14),np.float32)
for c in rows:
    a=cv2.imread(str(F/f"{c['view']}_{c['seed']}.png"),0)[::-1]
    a=a.reshape(10,256,10,144).transpose(0,2,1,3).reshape(100,256,144)
    assert a.max()==255 and a.mean()<150
    b=np.stack([cv2.resize(f,(108,192),interpolation=cv2.INTER_AREA) for f in a])
    out[c['view'],c['idx']]=np.pad(b,((0,0),(0,0),(2,2))).reshape(25,4,24,8,14,8).mean((1,3,5))/255
print('foreground fraction',out[:,48:].mean(),flush=True)
np.save(F/'alpha.npy',out)
