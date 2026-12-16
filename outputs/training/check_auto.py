from rtm_eval import *
import hybrid as dt
model=dt.models()
for start,src in [(1720,H.parent/'rtm_video.npz'),(4800,W/'blind_old.npz')]:
    d=np.load(src)
    xyz,R=dt.combine(model,d['points'],d['box'])
    f=np.arange(start,start+180)
    for name,p,r in [('old',d['xyz'],d['R']),('new',xyz,R)]:
        a,b,dist,e=score(12,f,p,r)
        print(start,name,'position,angle,end',dist.mean(),e.mean(),dist[-1],'axis',np.mean(abs(a-b),0))
        if name=='new':
            np.savetxt(H/f'auto_{start}.csv',np.c_[f,a,b,dist,e],header='frame,x,y,z,roll,pitch,yaw,pred_x,pred_y,pred_z,pred_roll,pred_pitch,pred_yaw,dist,angle',delimiter=',',comments='')
