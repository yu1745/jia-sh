from bulk_hip import *
import hashlib,csv
rows=[];motions=[];ys=[]
for i in range(1024):
 c,a,y,m=make(i)
 m['hash']=hashlib.sha256(a[:,10:25].tobytes()).hexdigest()
 m['id']=int(c['id'])
 rows.append(m);motions.append(a);ys.append(y)
 if i%128==127:print(i+1,flush=True)
assert len({m['hash'] for m in rows})==1024
with (report/'manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
np.savez(root/'motions.npz',a=np.stack(motions),y=np.stack(ys))
for n in [16,64,256,1024]:
 a=rows[:n];print(n,len(set(x['id'] for x in a)),sum(x['active'] for x in a),max(x['peak'] for x in a),max(x['slip'] for x in a),sum(x['attempt'] for x in a))
