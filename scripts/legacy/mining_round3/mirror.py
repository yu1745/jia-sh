from pathlib import Path
p=Path('outputs/training/mining/round3/verify.py')
s=p.read_text(encoding='utf-8-sig').replace(' for i,r in enumerate(rows):',""" reflected=mat[len(old):].reshape(-1,192,10,3)[:,:,[1,0,3,2,5,4,7,6,8,9],:].copy()
 reflected*=np.array([1,-1,-1],dtype='f')
 reflected[:,:,4:6]*=-1
 mirror=reflected.reshape(-1,5760)@mat.T
 for i,r in enumerate(rows):""").replace("  if r['git_blob'] in oldkeys", """  jm=np.argmax(mirror[i,:len(old)+i]);ms=mirror[i,jm]
  r.update(nearest_mirror=keys[jm],mirror_sim=round(float(ms),5),source_group='otaku' if r['path'].startswith('otaku/') else 'chinese' if 'chinese_songs' in r['path'] else 'other')
  if r['git_blob'] in oldkeys""").replace("r['issue']='similar'","r['issue']='similar'\n  elif not r['issue'] and ms>.72:r['issue']='mirror'")
p.write_text(s,encoding='utf8')
