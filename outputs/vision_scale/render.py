"""Seeded fixed-camera clips. Run from the project with the cached multi renderer."""
import json,subprocess,os,sys,random,math
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
os.chdir(W)
Path('scale').mkdir(exist_ok=True)
def patch(src,dst,*pairs):
    text=Path(src).read_text(encoding='utf8')
    for a,b in pairs:
        assert a in text,a
        text=text.replace(a,b)
    Path(dst).write_text(text,encoding='utf8')
patch('multi.js','scale.js',('./garment.js','./stressgarment.js'),('antialias:true','alpha:true,antialias:true'),('cam.fov=34;cam.position.set(dist*Math.sin(angle),1.05,dist*Math.cos(angle));cam.lookAt(0,1.05,0)','cam.fov=cfg.fov;cam.position.set(dist*Math.sin(angle),cfg.height,dist*Math.cos(angle));cam.lookAt(0,cfg.height,0)'),('scene.background=new T.Color(0xd0d5da)',"""scene.background=null;renderer.setClearColor(0,0)
  const cfg=window.cfg
  let idx=0
  for (const l of scene.children.filter(o=>o.isLight)){
    if(l.isHemisphereLight) l.intensity=cfg.ambient
    else {
      l.color.set(cfg.light)
      l.intensity=idx?cfg.key*.36:cfg.key
      l.position.set((idx?-1:1)*Math.cos(cfg.az)*5,idx?2:6,(idx?-1:1)*Math.sin(cfg.az)*5)
      idx++
    }
  }
  avatar.traverse(o=>{if(o.isMesh&&o.material.name.includes('body')){o.material.color.set(cfg.tint);o.material.roughness=cfg.rough}})
"""),("toDataURL('image/jpeg',.93)","toDataURL('image/png')"))
patch('makemulti.cjs','scale_build.cjs',('multi.js','scale.js'),('multi.html','scale.html'),("read('multiclips.txt')","JSON.stringify({...JSON.parse(read('multiclips.txt')),'15':JSON.parse(read('test15.txt'))['15']})"))
subprocess.run(['node','scale_build.cjs'],check=True)
jobs=[]
for tier in range(-1,4):
    for k in ([11,12,15] if tier<0 else [1,3,4,5,6,7,8,9,10]):
        n=json.loads((H.parent/f'labels/{k}.json').read_text(encoding='utf8'))['frames']
        for i in range(16 if tier<0 else 8):
            seed=684120+k*1000+tier*100+i
            rng=random.Random(seed);U=rng.uniform;C=rng.choice
            start=int((n-101)*(i+U(.1,.9))/16) if tier<0 else rng.randrange(n-100)
            jobs.append(dict(id=k,tier=tier,seed=seed,start=start,wear=C(['01','07','08']),sleeve=C(['0','.135','.087']),pants=C(['0','.42','.54','.665']),black=rng.random()<.14,tint=C([0xffffff,0x89b3de,0xffac86,0x98c9ad,0xd799e4,0x9898a5]),rough=U(.45,1),theta=U(-math.pi,math.pi),distance=U(7,10.5),height=U(.85,1.45),fov=U(28,44),key=U(1,3.8),ambient=U(.75,2.1),light=C([0xffdbb0,0xfffaff,0xb4dcff]),az=U(0,6.28),bg=C(['studio','park','hall']),quality=rng.randint(53,96),noise=U(0,5),blur=U(0,1.15),cut=U(.2,.82) if (i%4==3 if tier<0 else rng.random()<.2) else None))
(H/'manifest.json').write_text(json.dumps(jobs,indent=1))
p=[subprocess.Popen(['node',str(H/'worker.cjs'),str(i),'2']) for i in range(2)]
assert [q.wait() for q in p]==[0,0]
