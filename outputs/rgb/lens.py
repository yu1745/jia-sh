"""Reference framing presets. No reference images enter training."""
from render import H,W,np,cv2,json,subprocess,Path
def curtain(c,rng,wide):
    h,w=(144,256) if wide else (256,144)
    y,x=np.mgrid[0:h,0:w]/np.array([h,w])[:,None,None]
    phi=rng.uniform(-3,3)
    tone=np.array([86,91,112]) if wide else rng.uniform(165,212)+np.array([5,4,-3])
    folds=x*(16 if wide else 9)+.06*np.sin(6*y+phi)+.045*np.sin(24*x)
    light=1.+.11*np.sin(folds*6.28)+.035*np.cos(folds*12.56)+.07*np.cos(5*x+phi)-.115*y
    bg=light[:,:,None]*tone
    if not wide:
        seam=rng.uniform(.84,.89)+.006*np.cos(folds*6.28)
        bg[y<.045]=[223,224,219]
        floor=np.array([135,161,179])*(.85+.9*(y-.85)+.055*np.sin(x*16+phi))[:,:,None]
        bg=np.where((y>seam)[:,:,None],floor,bg)
        bg[abs(y-seam)<.006]*=.65
    else:
        cv2.rectangle(bg,(206,0),(255,144),(50,47,44),-1)
        for k in range(24,144,31):cv2.line(bg,(206,k),(255,k),(89,86,83),2)
        cv2.rectangle(bg,(0,0),(49,144),(129,156,171),-1)
        cv2.line(bg,(46,0),(67,144),(203,213,215),4)
    return cv2.GaussianBlur(np.clip(bg,0,255).astype('uint8'),(3,3),.75)
def make(wide):
    mode='wide' if wide else 'portrait'
    jobs=json.loads((H/'close.json').read_text())
    if wide:jobs=jobs[16:48]
    for c in jobs:
        r=np.random.default_rng(c['seed']+442)
        c.pop('shift',None)
        c.update(theta=r.uniform(-.135,.135),distance=r.uniform(2.85,3.8) if not wide else r.uniform(1.7,2.4),height=r.uniform(.92,1.26),aim=r.uniform(.895,.969) if not wide else r.uniform(1.08,1.2),cut=None,black=r.random()<.58,light=0xfffaff,ambient=r.uniform(1.6,2.45),key=r.uniform(1.4,2.6))
        c['fov']=float(np.rad2deg(2*np.arctan(r.uniform(*((1.02,1.26) if wide else (2.,2.15)))/(2*c['distance']))))
        cv2.imwrite(f"rgb/{mode}{c['seed']}_bg.png",curtain(c,r,wide))
    (H/(mode+'.json')).write_text(json.dumps(jobs,indent=1))
    js=Path('rgb.js').read_text(encoding='utf8')
    js=js.replace('L=160,x=(k%10)*L,y=(9-Math.floor(k/10))*L','L='+('256,A=144' if wide else '144,A=256')+',x=(k%10)*L,y=(9-Math.floor(k/10))*A').replace('1600,1600','L*10,A*10').replace('x,y,L,L','x,y,L,A').replace('cam.aspect=1;cam.fov=cfg','cam.aspect=L/A;cam.fov=cfg').replace('cam.lookAt(0,cfg.height,0)','cam.lookAt(0,cfg.aim,0)')
    Path('lens.js').write_text(js,encoding='utf8')
    Path('lens_build.cjs').write_text(Path('rgb_build.cjs').read_text().replace('rgb.js','lens.js').replace('rgb.html','lens.html'))
    wk=(H/'worker.cjs').read_text(encoding='utf-8-sig').replace('rgb.html','lens.html').replace('close.json',mode+'.json').replace("fs.readFileSync('rgb/'+c.seed","fs.readFileSync('rgb/'+mode+c.seed")
    Path('lens.cjs').write_text(wk.replace("path.join(__dirname,'"+mode+".json')","path.resolve('../outputs/rgb/"+mode+".json')"),encoding='utf8')
    subprocess.run(['node','lens_build.cjs'],check=True)
    subprocess.run(['node','lens.cjs',mode],check=True)
if __name__=='__main__':
    make(True);make(False)
