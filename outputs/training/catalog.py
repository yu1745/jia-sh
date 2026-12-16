from pathlib import Path
import sys,hashlib,urllib.request,urllib.parse,concurrent.futures as cf,json,re,time,csv
import numpy as np
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
import vmd6 as v
W=H.parents[1]/'work'/'vmdpool'
W.mkdir(exist_ok=True)
def get(url,path,sha=None):
 for t in range(3):
    try:
        b=path.read_bytes() if path.exists() else urllib.request.urlopen(url,timeout=22).read()
        if sha and hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()!=sha:raise ValueError('bad git blob')
        if not path.exists():path.write_bytes(b)
        return b
    except Exception:
        if t==2:raise
        time.sleep(1+t)
def entries():
 seen=set()
 for repo in ['motions'+str(i) if i>1 else 'motions' for i in [1,2,3,4,5,6,8]]:
    tree=json.loads(get('https://api.github.com/repos/Carlutic/'+repo+'/git/trees/main?recursive=1',W/(repo+'.json')))
    for x in sorted(tree['tree'],key=lambda x:-x.get('size',0)):
        s=x['path'];group=s.rsplit('/',1)[0]
        if not s.lower().endswith('.vmd') or x['size']<180000 or x['size']>13000000 or re.search('camera|镜头|カメラ|表情|face|lip|expression|口型',s.rsplit('/',1)[-1],re.I):continue
        if group in seen or x['sha'] in seen:continue
        seen.update((group,x['sha']))
        yield repo,tree['sha'],s,x['sha']
def parse(item):
 repo,commit,name,sha=item
 url='https://raw.githubusercontent.com/Carlutic/'+repo+'/'+commit+'/'+urllib.parse.quote(name)
 row=dict(repo=repo,path=name,git_blob=sha,url=url,status='error',usage='personal_only_training_rights_unverified' if repo=='motions8' else 'training_rights_unverified')
 try:
    b=get(url,W/(sha+'.vmd'),sha)
    tracks,end,_=v.read(b)
    if not 299<=end<=30000:raise ValueError('duration')
    a,info=v.extract(b)
    p=a['position'];q=a['rotation_xyzw']
    if not np.isfinite(np.c_[p,q]).all():raise ValueError('nonfinite')
    valid=not info['missing_translation_chain'] and len(tracks.get(v.HIGH,{}))>=10 and len(tracks.get(v.LOW,{}))>=10 and np.ptp(p,0).max()>.1
    fp=hashlib.sha256(np.round(np.c_[p,q],4).astype('<f4').tobytes()).hexdigest()
    row.update(status='candidate' if valid else 'review',sha256=info['sha256'],motion_hash=fp,frames=end+1,flags=len(info['inspect_frames']),x_span=np.ptp(p[:,0]),z_span=np.ptp(p[:,2]))
    if valid:np.savez_compressed(W/(sha+'.npz'),position=p.astype('f'),rotation=q.astype('f'),inspect=info['inspect_frames'])
 except Exception as e:row['reason']=str(e)[:100]
 return row
if __name__=='__main__':
 start=time.time();items=list(entries());print('pool',len(items),flush=True)
 with cf.ThreadPoolExecutor(6) as pool:
    rows=[]
    for row in pool.map(parse,items):
        rows.append(row)
        if len(rows)%20==0:print(len(rows),sum(r['status']=='candidate' for r in rows),round(time.time()-start),flush=True)
 seen=set()
 for p in (H.parent/'labels').glob('*.npz'):
    a=np.load(p);seen.add(hashlib.sha256(np.round(np.c_[a['position'],a['rotation_xyzw']],4).astype('<f4').tobytes()).hexdigest())
 for r in rows:
    if r['status']=='candidate':
        if r['motion_hash'] in seen:r['status']='duplicate'
        seen.add(r['motion_hash'])
 with open(H/'motion_catalog.csv','w',encoding='utf-8-sig',newline='') as h:
    writer=csv.DictWriter(h,fieldnames='repo path git_blob url status usage sha256 motion_hash frames flags x_span z_span reason'.split());writer.writeheader();writer.writerows(rows)
 print({s:sum(r['status']==s for r in rows) for s in set(r['status'] for r in rows)},flush=True)
