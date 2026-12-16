from pathlib import Path
import subprocess,sys,os
root=Path(__file__).resolve().parents[2]
os.chdir(root/'work')
def patch(src,dst,changes):
    text=Path(src).read_text(encoding='utf8')
    for a,b in changes:
        assert a in text,a
        text=text.replace(a,b)
    Path(dst).write_text(text,encoding='utf8')
patch('multi.js','vis1.js',[('scene.background=new T.Color(0xd0d5da)',"""scene.background=new T.Color(wear==='08'?0x394857:0xd0d5da)
  for(const light of scene.children.filter(o=>o.isLight)){
    light.base??=light.intensity
    light.intensity=light.base*(wear==='08'?(light.isHemisphereLight?.6:1.35):1)
    if(light.isDirectionalLight) light.color.set(wear==='08'?0xffd5a5:0xfffaff)
  }""")])
patch('makemulti.cjs','visbuild.cjs',[('multi.js','vis1.js'),('multi.html','vis1.html')])
patch('multi.cjs','vis1.cjs',[('multi.html','vis1.html'),("process.argv[2]==='test'?[11]:[1,3,4,5,6,7,8,9,10]",'[12,11,1,3,4,5,6,7,8,9,10]'),('k<8','k<(id===12||id===11||id===1?8:4)'),('view=0','view=id===12?0:1'),('const theta=view?', 'const theta=false?'),('distance=view?', 'distance=false?'),("['01','07','08'][(id+k)%3]","'08'"),('wear,theta,distance)',"wear,theta,distance,wear==='08'?'.135':'0',wear==='08'?'.54':'0')")])
patch('multiextract.py','vis1extract.py',[('multi.cjs','vis1.cjs'),("Path('multi')","Path('vis1')"),('if j==7 and v:', 'if v:')])
subprocess.run(['node','visbuild.cjs'],check=True)
subprocess.run([sys.executable,'-B','vis1extract.py'],check=True)
