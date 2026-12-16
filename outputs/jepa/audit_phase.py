from audit_real import *
def phase():
 rows=[]
 for f in sorted(B.glob('BV*0.npz')):
  if 'resnet' in f.name or 'k6_space' in f.name:continue
  ar=np.load(f);w=ar['pred'];s=ar['starts']
  # Same central 3.8 seconds and same anchors throughout the sweep.
  left=np.where((s%60==0)&(s<=s[-1]-126))[0]
  for j,name in enumerate(names):
   for t in range(6,127,6):
    x=w[left,j,126:]
    y=w[left+t//6,j,126-t:240-t]
    rows.append(dict(clip=f.stem,model=name,frames=t,**report(x,y)))
 write('phase.csv',rows)
if __name__=='__main__':phase()
def control():
 rows=[]
 for f in sorted(B.glob('BV*0.npz')):
  if 'resnet' in f.name or 'k6_space' in f.name:continue
  ar=np.load(f);w=ar['pred'];s=ar['starts']
  for j,name in enumerate(names):
   for alt in (0,1,2):
    a=fuse(w[:,j],s,0,alt)[30:]
    b=fuse(w[:,j],s,30,alt)
    rows.append(dict(clip=f.stem,model=name,schedule=['12','6+18','disjoint'][alt],**report(a,b),display_mae=abs(a[:,12:]-b[:,12:]).mean(),turns0=len(events(a)),turns1=len(events(b))))
 write('control.csv',rows)
if __name__=='__main__':control()

