import numpy as np, csv, struct, pathlib, hashlib, re, unicodedata, collections
from concurrent.futures import ThreadPoolExecutor
P=pathlib.Path(__file__).resolve().parent
R=P.parents[2]
W=R/'work/vmdpool'
rows=[r for r in csv.DictReader(open(P.parent/'motion_catalog.csv',encoding='utf-8-sig')) if r['status']=='candidate']
for p in sorted((R/'outputs/samples').glob('*.vmd')):
 rows.append(dict(repo='existing',git_blob=p.stem,path=p.name,flags=0,usage='existing_review'))
dtype=[('name','S15'),('f','<u4'),('v','<f4',7),('c','u1',64)]
joints=['左腕','右腕','左足','右足','左足IK','右足IK','左ひじ','右ひじ','上半身','下半身']
fields=['L_arm','R_arm','L_leg','R_leg','L_foot_ik','R_foot_ik','L_elbow','R_elbow','upper','lower']
def read(r):
 old=r['repo']=='existing'
 if not old:r['usage']='personal_only_no_redistribution_no_commercial_training_unverified' if r['repo']=='motions8' else 'no_training_license_confirmed'
 f=(R/'outputs/samples'/r['path']) if old else (W/(r['git_blob']+'.vmd'))
 b=f.read_bytes();u=np.frombuffer(b,dtype=dtype,offset=54,count=struct.unpack_from('<I',b,50)[0])
 n=int(u['f'].max())+1
 active=np.zeros(n,dtype=bool);descriptors=[];issues=[]
 for k,j in enumerate(joints):
  key=j.replace('IK','ＩＫ').encode('cp932')
  mask=u['name'].astype('S'+str(len(key)+1))==key
  if 'IK' in j:mask |= u['name'].astype('S'+str(len(j.encode('cp932'))+1))==j.encode('cp932')
  a=u[mask];a=a[np.argsort(a['f'],kind='stable')]
  fr=a['f'].astype(int);v=a['v'].astype(float);r[fields[k]]=len(a)
  if len(a)==0:
   issues.append(fields[k]);descriptors.append(np.zeros((n,3))); continue
  q=v[:,3:];lens=np.linalg.norm(q,axis=1)
  if min(lens)<1e-8 or not np.isfinite(v).all() or a['c'][:,:16].max()>127:issues.append('invalid_'+fields[k])
  q/=np.maximum(1e-8,lens[:,None]);q[q[:,3]<0]*=-1
  data=v[:,:3] if k in (4,5) else q[:,:3]
  if k in (4,5): data=data/5.
  jump=np.linalg.norm(np.diff(data,axis=0),axis=1)
  if len(fr)<3 or jump.sum()<.02:issues.append('static_'+fields[k])
  change=jump>.001
  for x,y in zip(fr[:-1][change],fr[1:][change]):active[x:y+1]=True
  descriptors.append(np.stack([np.interp(np.arange(n),fr,d) for d in data.T],1))
 a=np.flatnonzero(active)
 if a.size<300:issues.append('short')
 if int(r['flags']):issues.append('root_jump')
 title=r['path'].split('/')[1] if not old else r['path']
 if re.search('erotic|futa|sexua|乳|おっぱい|foot_punish|短裙|萝莉|腰振',title,re.I):issues.append('content_review')
 r.update(active_frames=len(a),start=a[0] if a.size else -1,end=a[-1] if a.size else -1,issues=';'.join(issues))
 mat=np.column_stack(descriptors)[a[0]:a[-1]+1] if a.size else np.zeros((1,30))
 # Rotation and IK temporal signatures. Compare the same relative timeline, including trim-insensitive active endpoints.
 sig=mat[np.linspace(0,len(mat)-1,192).round().astype(int)]
 sig=sig-sig.mean(0)
 return sig.ravel()/max(np.linalg.norm(sig),1e-8)
with ThreadPoolExecutor(4) as pool:S=np.stack(list(pool.map(read,rows)))
C=S@S.T;np.fill_diagonal(C,-2)
links=[];parent=list(range(len(rows)))
def root(i):
 while parent[i]!=i:i=parent[i]
 return i
def link(i,j,reason):
 if root(i)!=root(j):parent[root(j)]=root(i)
 links.append(dict(a=rows[i]['path'],b=rows[j]['path'],similarity=round(C[i,j],4),reason=reason))
names={}
for i,r in enumerate(rows):
 if r['repo']=='existing':continue
 k=unicodedata.normalize('NFKC',r['path'].split('/')[1]).lower()
 k=re.sub('[_ .-]','',k)
 for pat in ['pattern','motion','儌乕僔儑儞','bboombboom','danceofthetail','mememe','version','samsara','萝莉神的安魂曲','pelo','calabria']:
  if (k.startswith(pat) and re.fullmatch(pat+'[0-9]*',k)) or (pat not in ('motion','version','pattern') and pat in k):
   k=pat
 if k in names:link(names[k],i,'title_family')
 names[k]=i
for i,j in zip(*np.where(np.triu(C,1)>.72)):link(i,j,'motion')
old=[i for i,r in enumerate(rows) if r['repo']=='existing']
oldgroups={root(i) for i in old}
for i,r in enumerate(rows):
 g=root(i);group=rows[g]['git_blob'];bucket=int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%100
 nearest=np.argmax(C[i,old]);r.update(group=group,nearest_existing=rows[old[nearest]]['path'],similarity_existing=round(C[i,old[nearest]],4),split='existing' if i in old else 'review' if r['issues'] or g in oldgroups else 'test' if bucket<10 else 'dev' if bucket<20 else 'train')
def save(name,lines):
 with open(P/name,'w',encoding='utf-8-sig',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in lines for k in r)));w.writeheader();w.writerows(lines)
save('quality.csv',rows);save('groups.csv',links);save('eligible.csv',[x for x in rows if x['split'] in ('train','test','dev')])
print(collections.Counter(r['split'] for r in rows),len(links))
print(collections.Counter(e for r in rows for e in r['issues'].split(';')))
for k in 'train dev test'.split():
 s=[r for r in rows if r['split']==k];print(k,len(s),len({r['group'] for r in s}),sum(int(r['active_frames']) for r in s))
print('highest',sorted([(r['similarity_existing'],r['path'],r['nearest_existing']) for r in rows if r['repo']!='existing'])[-4:])


