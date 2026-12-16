from depth import *
from multiview import target
import json
torch.set_num_threads(2)
rows=[]
def test(group,f,mode,t,y):
    rows.append([group,f,mode,len(y),np.abs(t-y).mean(),np.ptp(t),np.ptp(y),np.mean(abs(np.diff(y-t))),np.abs(t).mean()])
for j in range(8):
 for v in range(2):
    a=np.load(dt.W/f'multi/11_{j}_{v}.npz')
    d=a['xy'][:,-1];t=-(d-d[0])/.105
    y=-infer(a['z'],a['xy'][:,34:37],1)
    test('views'+str(v),a['frames'][0],'depth',t,y)
for k,f,path in [(11,2450,dt.W/'fresh11.npz'),(12,1720,HERE.parent/'rtm_video.npz'),(12,4800,dt.W/'blind_old.npz'),(11,5940,dt.W/'deep11.npz'),(11,4500,dt.W/'check11.npz'),(11,2160,dt.W/'final11.npz')]:
    a=np.load(path)
    t=-target(k,np.arange(f,f+180),0)[0][:,2]
    y=-infer(a['points'],a['box'])
    old=-a['xyz'][:,2] if f in (5940,4500,2160) else np.loadtxt(HERE/f'mv_auto{f}.csv',skiprows=1,delimiter=',')[:,19]
    test('auto',f,'split',t,old);test('auto',f,'depth',t,y)
    np.savetxt(HERE/f'depth_{f}.csv',np.c_[np.arange(f,f+180),t,old,y],delimiter=',',header='frame,vmd_x,split_x,depth_x',comments='')
for row in rows:print(*row[:3],np.round(row[4:],3))
print(np.mean([r[4:] for r in rows[:16]],0))
with open(HERE/'depth_metrics.csv','w',newline='') as h:
    w=csv.writer(h);w.writerow(['set','frame','mode','n','mae','span_ref','span_pred','delta_mae','zero_mae']);w.writerows(rows)

