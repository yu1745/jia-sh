from pathlib import Path
import numpy as np,cv2,json,os,subprocess
H=Path(__file__).resolve().parent
W=H.parents[1]/'work'
os.chdir(W)
Path('rgb').mkdir(exist_ok=True)
def background(c,rng):
    size=960
    bg=np.zeros((size,size,3),np.uint8)
    def color(a,b):return tuple(int(i) for i in rng.integers(a,b,3))
    def line(x,y,u,v,col,w=1):cv2.line(bg,(x,y),(u,v),col,w,cv2.LINE_AA)
    y=490
    if c['bg']=='park':
        bg[:]=(226,201,158)
        for i in range(75):
            x=int(rng.integers(0,960));r=int(rng.integers(28,85))
            line(x,480,x,340,(53,74,87),10)
            cv2.circle(bg,(x,int(rng.integers(270,440))),r,(48,int(rng.integers(73,154)),77),-1)
        bg[y:]=(100,143,120)
        bg[560:710]=(162,168,173)
    else:
        bg[:]=color(105,220)
        for x in range(0,960,126):
            cv2.rectangle(bg,(x,180),(x+110,y-50),color(165,242) if c['bg']=='studio' else color(38,128),-1)
            line(x+55,180,x+55,y-50,(132,134,126),4)
            line(x,310,x+110,310,(132,134,126),4)
        line(0,446,960,446,(71,68,72),6)
        bg[y:]=color(78,168)
        for x in range(-1200,2400,90):line(480,y,x,960,(84,87,116))
        for yy in (505,529,570,632,735,905):line(0,yy,960,yy,(88,89,113))
    return cv2.GaussianBlur(bg,(9,9),2.3)

if __name__=='__main__':
    jobs=json.loads((H.parent/'vision_scale/manifest.json').read_text())
    for c in jobs:
        lens=np.random.default_rng(c['seed']+1)
        c['height']=float(lens.uniform(.86,1.04))
        c['fov']=float(np.rad2deg(2*np.arctan(lens.uniform(2.35,2.77)/(2*c['distance']))))
        if c['tier'] in (0,1):
            t=np.linspace(0,1,100)
            shift=lens.uniform(.7,1.55)*lens.choice([-1,1])*np.sin((t-.5)*np.pi)*.5
            c['shift']=shift.tolist()
    (H/'close.json').write_text(json.dumps(jobs,indent=1))
    for c in jobs:
        bg=background(c,np.random.default_rng(c['seed']))
        cv2.imwrite(f"rgb/{c['seed']}_bg.png",cv2.resize(bg,(160,160),interpolation=cv2.INTER_AREA))
    js=Path('scale.js').read_text()
    i=js.index('  renderer.setSize(224,224,false)',js.index('window.capture='))
    j=js.index(' resize();load();',i)
    js=js[:i]+"""
  const k=f-cfg.start,L=160,x=(k%10)*L,y=(9-Math.floor(k/10))*L
  if(k===0){
    renderer.setPixelRatio(1);renderer.setSize(1600,1600,false)
    renderer.setScissorTest(true)
    if(window.lastBG)window.lastBG.dispose()
    window.lastBG=new T.CanvasTexture(window.back)
    window.lastBG.colorSpace=T.SRGBColorSpace
  }
  if(cfg.shift){const d=cfg.shift[k];avatar.position.x-=d*Math.sin(angle);avatar.position.z-=d*Math.cos(angle)}
  scene.background=window.lastBG
  renderer.setViewport(x,y,L,L);renderer.setScissor(x,y,L,L)
  cam.aspect=1;cam.fov=cfg.fov;cam.position.set(dist*Math.sin(angle),cfg.height,dist*Math.cos(angle));cam.lookAt(0,cfg.height,0);cam.clearViewOffset();cam.updateMatrixWorld()
  renderer.render(scene,cam)
  if(cfg.cut!==null){
    const edge=.5+(cfg.height-cfg.cut)/(2*Math.tan(cfg.fov*Math.PI/360)*dist)
    renderer.setScissor(x,y,L,Math.max(0,Math.round((1-edge)*L)))
    renderer.setClearColor(0x202020,1);renderer.clear(true,false,false)
  }
  if(k===99)return renderer.domElement.toDataURL('image/png').split(',')[1]
 }
 window.gpuName=()=>{const gl=renderer.getContext();return gl.getParameter(gl.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)}
 """+js[j:]
    Path('rgb.js').write_text(js,encoding='utf8')
    Path('rgb_build.cjs').write_text(Path('scale_build.cjs').read_text(encoding='utf-8-sig').replace('scale.js','rgb.js').replace('scale.html','rgb.html'),encoding='utf8')
    subprocess.run(['node','rgb_build.cjs'],check=True)
    subprocess.run(['node',str(H/'worker.cjs'),*__import__('sys').argv[1:]],check=True)


