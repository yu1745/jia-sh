from pathlib import Path
src=Path('original.js').read_text()
src=src[src.index('import * as T'):src.index('function pose(){')]+Path('rocket/pose.txt').read_text()+src[src.index(' shadow.position.set'):]
src=src[:src.index('new GLTFLoader().parse')]+"""Promise.all(Object.entries(MODELS).map(async ([name,encoded])=>{
 const g=await new GLTFLoader().parseAsync(decode(encoded),'')
 rigs[name]=rig(g.scene);scenes[0].add(g.scene)
})).then(()=>{
 $('wear').onchange=()=>show(i)
 $('error').textContent=''
"""+src[src.index(' function resize()'):]
src=src.replace("},err=>{$('error').textContent=String(err)})","}).catch(err=>{console.error(err);$('error').textContent=String(err)})")
src="import {garment} from './garment.js'\n"+src.replace("regsxx","").replace("rigs[name]=rig(g.scene);","rigs[name]=rig(g.scene);rigs[name].cut=garment(g.scene,name);").replace(" B=map"," rigs[key].cut($('sleeve').value,$('pants').value)\n B=map").replace(" $('wear').onchange=", " $('sleeve').onchange=$('pants').onchange=$('wear').onchange=")
Path('app.js').write_text(src)
temp=Path('original.html').read_text().replace('MODEL="__MODEL__"','MODELS=__MODEL__').replace('Xbot · 骨骼重定向','<span id="modelInfo">准备中</span>')
temp=temp[:temp.index('<option value="base"')]+'''<option value="01">短袖牛仔裤</option><option value="07">休闲外套</option><option value="08">无袖上衣</option>'''+temp[temp.index('</select><select id="clip"'):]
temp=temp.replace('短袖牛仔裤','粉色衬衫').replace('无袖上衣','灰色短袖').replace('<select id="clip"', '''<select id="sleeve" aria-label="袖长"><option value="0">原袖长</option><option value=".135">短袖</option><option value=".087">小袖</option></select><select id="pants" aria-label="裤长"><option value="0">原裤长</option><option value=".42">七分裤</option><option value=".54">及膝裤</option><option value=".665">短裤</option></select><select id="clip"''').replace('max-width:1170px','max-width:1380px').replace('</style>', 'header{gap:7px}header select,header button{padding:8px} @media(max-width:1250px){header h1{font-size:17px}} </style>')
Path('template.html').write_text(temp)
build=Path('oldbuild.cjs').read_text().replace("read('model.txt')","JSON.stringify(Object.fromEntries(['01','07','08'].map(k=>[k,fs.readFileSync('rocket/'+k+'.glb').toString('base64')])))").replace("read('template.html')","('<!doctype html><!--'+read('rocket/LICENSE.md')+'-->'+read('template.html').slice(15))")
Path('build.cjs').write_text(build)
cap=Path('oldcapture.js').read_text()
cap=cap[cap.index(' window.capture='):cap.index(' resize();load();')].replace('scene.fog=null','scene.fog=new T.Fog(0xd0d5da,50,100)')
cap=cap.replace('window.capture=(id,f,wear)=>', 'window.capture=(id,f,wear,sleeve="0",pants="0")=>').replace("$('wear').value=wear;i=f;pose()", "$('wear').value=wear;$('sleeve').value=sleeve;$('pants').value=pants;i=f;pose()")
Path('capture.js').write_text(src.replace(' resize();load();',cap+' resize();load();'))
Path('makecap.cjs').write_text(build.replace('app.js','capture.js').replace('../outputs/viewer.html','capture.html'))
