from multiview import *
import cv2,json,base64
from rtm_eval import six
from rtm_data import fetch,crop
import hybrid
torch.set_num_threads(3)
def tokens(images):
    from dino_backbone import encode
    return np.concatenate([encode(images[t:t+8]) for t in range(0,len(images),8)])
def video(path,box):
    cap=cv2.VideoCapture(str(path))
    out=[]
    for cx,cy,L in box:
        ok,img=cap.read();assert ok
        out.append(cv2.warpAffine(img,np.array([[L/224,0,cx-L/2],[0,L/224,cy-L/2]]),(224,224),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE))
    cap.release()
    return np.stack(out)
def evaluate():
    models=[load('pose'),load('fusion')]
    nets=hybrid.models()
    stats=[];records={}
    def test(name,k,f,theta,z,box,feat,stride,imgs=None,gt=None):
        p,A=target(k,f,theta)
        a=six(p,A)
        assert np.isfinite(feat).all()
        entry=dict(frame=int(f[0]),a=a.tolist(),det=z.tolist())
        if imgs is not None:
            entry['images']=[base64.b64encode(cv2.imencode('.jpg',im)[1]).decode() for im in imgs]
            entry['gt']=gt.tolist()
        table=[f[:,None],a]
        for mode in ('pose','fusion','hybrid'):
            if mode=='hybrid':
                if stride!=4:continue
                q,B=hybrid.combine(nets,z,box)
            else:
                q,B=infer(models[int(mode=='fusion')],z,box,feat if mode=='fusion' else None,stride)
            assert np.allclose(np.linalg.det(B),1,atol=2e-4)
            b=six(q,B)
            b[:,3:]-=360*np.round((b[0,3:]-a[0,3:])/360)
            delta=np.abs((b[:,3:]-a[:,3:]+180)%360-180)
            err=np.degrees(np.arccos(np.clip(((A*B).sum((1,2))-1)/2,-1,1)))
            dist=np.linalg.norm(q-p,axis=1)
            row=[name,k,f[0],mode,len(f),dist.mean(),err.mean(),*abs(a[:,:3]-b[:,:3]).mean(0),*delta.mean(0)]
            stats.append(row)
            entry[mode]=dict(b=b.tolist(),err=err.tolist(),dist=dist.tolist())
            table.append(b)
        if stride==4:
            print(name,[(r[3],*np.round([r[5],r[6],r[7],r[-1]],2)) for r in stats[-3:]])
            names=['frame']+[s+'_'+a for s in ('vmd','pose','fusion','hybrid') for a in ('x','y','z','roll','pitch','yaw')]
            np.savetxt(HERE/f'mv_{name}.csv',np.column_stack(table),delimiter=',',header=','.join(names),fmt='%.6f',comments='')
            if imgs is not None:records[name]=entry
    for j in range(8):
        for v in [0,1]:
            read(11,j,v)
            c=np.load(W/f'multi/11_{j}_{v}.npz')
            test('holdout_views',11,c['frames'],float(c['theta']),c['z'],c['xy'][:,34:37],c['features'],1)
    fixed=fetch()
    for key in [12,420,3330,6780]:
        u,z,feat,f=fixed[key]
        test('dev'+str(f[0]),12,f,0,z,u[:,34:37],feat,4)
    for k,start,src,path in [(11,2450,W/'fresh11.npz',HERE.parent/'holdout11.mp4'),(12,1720,HERE.parent/'rtm_video.npz',HERE.parent/'rtm_input.mp4'),(12,4800,W/'blind_old.npz',W/'blind.mp4')]:
        d=np.load(src)
        imgs=video(path,d['crops'])
        vis=tokens(imgs[:,:,:,::-1].copy())
        f=np.arange(start,start+len(imgs))
        if k==11:
            gt=np.array([r[1][:34] for r in json.loads((W/'freshview/11.json').read_text())]).reshape(-1,17,2)
        else:
            p=np.fromfile(W/'joints_12.bin',np.float32).reshape(-1,18,3)[f,:17]
            gt=(p[:,:,:2]-[0,1.05])/[1,-1]/(9-p[:,:,2:])/dt.FOV+.5
        gt=(gt-d['box'][:,None,:2])/d['box'][:,None,2:]*224+112
        test('auto'+str(start),k,f,0,d['points'],d['box'],vis,4,imgs,gt)
    with (HERE/'multiview_metrics.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['set','id','frame','model','n','position','rotation','forward','lateral','height','roll','pitch','yaw']);w.writerows(stats)
    for group in ('holdout','dev','auto'):
        for mode in ['pose','fusion','hybrid']:
            rows=[r[5:] for r in stats if r[0].startswith(group) and r[3]==mode]
            if rows:print(group,mode,np.mean(rows,0).round(3))
    (W/'multiview.json').write_text(json.dumps(records,allow_nan=False))
if __name__=='__main__':evaluate()

