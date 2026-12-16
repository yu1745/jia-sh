from rtm_eval import *
import hybrid as dt
def evaluate():
    net=dt.models()
    fixed=fetch()
    db=json.loads((W/'rtmplay.json').read_text())
    rows=[]
    for k in [12,420,3330,6780,1,3,'full']:
        if k=='full':
            d=np.load(H.parent/'rtm_video.npz')
            box=d['box'];z=d['points'];f=np.arange(1720,1900)
            p0=d['xyz'];R0=d['R'];ref=12
            _,_,dist0,e0=score(ref,f,p0,R0)
        else:
            u,z,v,f=fixed[k];box=u[:,34:];ref=k
            prev=db[str(k)]['aligned']
            dist0=np.array(prev['dist']);e0=np.array(prev['err'])
        xyz,R=dt.combine(net,z,box)
        a,b,dist,e=score(ref,f,xyz,R)
        assert np.isfinite(b).all() and np.allclose(np.linalg.det(R),1,atol=1e-4)
        delta=(b[:,3:]-a[:,3:]+180)%360-180
        row=[k,dist0.mean(),dist.mean(),e0.mean(),e.mean(),*abs(b[:,:3]-a[:,:3]).mean(0),*abs(delta).mean(0)]
        print(k,np.round(row[1:],3))
        rows.append(row)
        db[str(ref)]['auto2' if k=='full' else 'net2']=dict(b=b.tolist(),err=e.tolist(),dist=dist.tolist())
        np.savetxt(H/f'hybrid_{k}.csv',np.c_[f,a,b,dist,e],header='frame,x,y,z,roll,pitch,yaw,pred_x,pred_y,pred_z,pred_roll,pred_pitch,pred_yaw,dist,angle',delimiter=',',comments='')
    rows.append(['mean_valid',*np.mean([r[1:] for r in rows[:4]],axis=0)])
    print('validation mean',np.round(rows[-1][1:],3))
    with (H/'hybrid_compare.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['key','old_mmd','new_mmd','old_deg','new_deg','X_mae','Y_mae','Z_mae','Roll_mae','Pitch_mae','Yaw_mae']);w.writerows(rows)
    (W/'tcnplay.json').write_text(json.dumps(db,allow_nan=False))
if __name__=='__main__':evaluate()
