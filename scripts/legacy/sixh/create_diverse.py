from pathlib import Path
src=Path('outputs/sixh/travel.py').read_text()
src=src.replace("'travel'","'diverse'").replace('9864','4639').replace('3000000+i','4000000+i')
src=src.replace(' rigs={};bank={}',""" rigs={};bank={}
 used={}
 for part in ('train','extra','travel'):
  for f in (P/part).glob('s???.json'):
   for c in json.loads(f.read_text())['jobs']:used.setdefault(c['id'],[]).append(c['start'])""")
src=src.replace('  windows=[]',"""  windows=[]
  occupied=np.zeros(len(a),bool)
  for t in used.get(k,[]):occupied[max(0,t-60):t+61]=True""").replace('   b=root[start:start+100]','   if occupied[start]:continue\n   b=root[start:start+100]')
src=src.replace('   co,si=',"""   for field in ('wear','pants','sleeve','tint','light','rough','black'):
    c[field]=configs[int(rng.integers(len(configs)))][field]
   c['ambient']=float(rng.uniform(1.1,2.7));c['key']=float(rng.uniform(1.15,3.0))
   c['az']=float(rng.uniform(0,6.283))
   co,si=""").replace('rng.uniform(-.72,.72)','rng.uniform(-.54,.54)').replace('2.65,4.7','2.8,4.55')
src=src.replace('high=groups[2][:6700];mid=groups[1][:13800-len(high)]','high=groups[2][:3500];mid=groups[1][:10200-len(high)]')
Path('outputs/sixh/diverse.py').write_text(src)
