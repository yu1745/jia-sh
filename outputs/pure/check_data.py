from pathlib import Path
import numpy as np,json,subprocess
root=Path(__file__).resolve().parent
W=root.parents[1]/'work';Q=W/'pure'
cs=[r for r in json.loads((root/'plan.json').read_text()) if (Q/f"{r['index']}.npy").exists()]
held=json.loads((root.parent/'distill/full.json').read_text())
assert len(set(c['id'] for c in cs)&set(c['id'] for c in held))==0
dev={r['id'] for r in cs[::20]}
orig=(W/'sixh/rig.cjs').read_text()
result={}
for a in ['01','03','05','07','08','09','02','04']:
 if a in ('02','04'):c=held[0]
 else:c=next(c for c in cs if c['actual']==a)
 k=c['id'];start=c['start']
 code=orig[:orig.index('for(const file')]+f"{{const id={k};const b=fs.readFileSync('sixh/motion/'+id+'.raw').subarray({start*348},{(start+240)*348});\n"+orig[orig.index(' data=new Float32Array(b.buffer'):orig.index(' fs.writeFileSync(path.join(W,')]+""" fs.writeFileSync('pure/test.bin',Buffer.from(out.buffer))}"""
 (Q/'test.cjs').write_text(code.replace('rocket/01.glb',f'rocket/{a}.glb'))
 subprocess.run(['node',str(Q/'test.cjs')],cwd=W,check=True)
 x=np.fromfile(Q/'test.bin','f').reshape(-1,17,3)
 y=np.fromfile(W/f'sixh/motion/{k}.bin','f').reshape(-1,17,3)[start:start+240]
 result[a]=float(np.linalg.norm(x-y,axis=-1).max()*1000)
print(result)
(root/'checked.json').write_text(json.dumps(dict(max_joint_difference_mm=result,train=[c['index'] for c in cs if c['id'] not in dev],monitor=[c['index'] for c in cs if c['id'] in dev]),indent=2))
