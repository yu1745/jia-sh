from pathlib import Path
w=Path('work/mining_round2')
s=(w/'fetch.py').read_text(encoding='utf-8-sig')
s=s.replace('  url=',"""  if any(k in f for k in ('stages/','wagu/','walk.vmd','run.vmd','/model/','walk_n_run/','/kl/','/12/Haku','/12/Luka','/12/Teto','/12/Rin','/Pico/LEFT','/Pico/RIGHT','SpringShowerR.vmd','_R.vmd','Koneko2.vmd')):continue
  if i['sha'] in [a['sha'] for a in tasks] or Path('work/vmdpool',i['sha']+'.vmd').exists():continue
  url=""")
(w/'fetchmore.py').write_text(s,encoding='utf8')
