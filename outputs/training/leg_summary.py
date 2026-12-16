from render_real import w,o,np
import csv
a=np.load(w/'legresults.npz')
seg,valid,conf,q,anchor,y,pts=[a[k] for k in ('seg','valid','conf','q','anchor','dof','pts')]
assert len(y)==8880 and np.isfinite(y[valid]).all()
assert not valid[4715:5077].any()
def summary(use):
    m=use&valid
    if not m.any():return [0]+[None]*10
    return [int(m.sum()),*conf[m].mean(0),q[m].mean(),int(anchor[m].sum()),*np.ptp(y[m,:3],axis=0),np.ptp(y[m,5])]
t=np.arange(len(y))/30
with (o/'legs_by_second.csv').open('w',newline='') as f:
 writer=csv.writer(f);writer.writerow(['start_s','n','shoulder','hip','knee','ankle','quality','anchors','span_x','span_y','span_z','span_yaw'])
 for i in range(296):writer.writerow([i,*summary((t>=i)&(t<i+1))])
for i,j in [(0,296),(0,5),(16,21),(27,32),(95,105),(214,224),(260,270),(286,296)]:
 print(i,j,np.round(summary((t>=i)&(t<j)),3))
print('outside',np.mean(pts[valid,15:,1]>479),np.mean(pts[valid,13:15,1]>479))
for k in np.unique(seg[valid]):
 m=(seg==k)&valid
 print('segment',k,t[m][[0,-1]],np.round(summary(m),3))
print('quality over threshold',sum(q[valid]>=.65))
