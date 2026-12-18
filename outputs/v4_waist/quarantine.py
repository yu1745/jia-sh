from fix_ik import *
import struct,unicodedata
# Only read parent curves. An unchanged parent has no effect on existing packed clips.
def check(k):
 buf=files[k].read_bytes()
 keys=np.frombuffer(buf,dtype=[('name','S15'),('rest','V96')],count=struct.unpack_from('<I',buf,50)[0],offset=54)
 tr={}
 for name in ['全ての親','左足IK親','右足IK親']:
  mask=np.zeros(len(keys),bool)
  for spelling in {name,name.replace('IK','ＩＫ')}:
   prefix=spelling.encode('cp932')
   mask |= np.char.startswith(keys['name'],prefix)
  for t in np.flatnonzero(mask):
   key,f,*z=v.KEY.unpack_from(buf,54+int(t)*111)
   if unicodedata.normalize('NFKC',key.split(b'\0')[0].decode('cp932','replace'))==name:tr.setdefault(name,{})[f]=(z[:-1],z[-1][:16])
 return tr
rows=[]
for k in sorted(set(lab['ids'])):
 tr=check(k)
 for i in np.flatnonzero(lab['ids']==k):
  c=recipes[i];u=c['start']
  changed=False
  for track in tr.values():
   frames=np.array(sorted(track));lo=max(0,frames.searchsorted(u)-1);hi=frames.searchsorted(u+240)+1
   if any(np.max(np.abs(track[f][0][:6]))>1e-5 for f in frames[lo:hi]):changed=True
  z=np.load(W/'semantic_v4/rig'/('%d.npz'%lab['source_rows'][i]))
  off=int(z['offset']);dist=audit(z['j'][off:off+240])
  rows.append([int(i),int(k),int(changed),int((dist>.35).sum()),float(dist.max())])
rows=np.array(sorted(rows))
assert np.array_equal(rows[:,0],np.arange(len(lab['ids'])))
np.savetxt(H/'quarantine.csv',rows,fmt=['%d','%d','%d','%d','%.4f'],delimiter=',',header='row,id,parent,far_frames,max_m')
for z in [rows[:N],rows[N:D],rows[D:]]:
 print(len(z),z[:,2].sum(),(z[:,3]>=10).sum(),((z[:,2]>0)|(z[:,3]>=10)).sum())
