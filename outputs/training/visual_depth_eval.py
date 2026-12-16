from visual_depth import infer,HERE,dt,torch,np,csv
from multiview_eval import tokens,video,target
from depth import infer as previous
W=dt.W
O=HERE.parent
clips=[(11,2450,W/'fresh11.npz',O/'holdout11.mp4'),(12,1720,O/'rtm_video.npz',O/'rtm_input.mp4'),(12,4800,W/'blind_old.npz',W/'blind.mp4'),(11,5940,W/'deep11.npz',O/'deep11.mp4'),(11,4500,W/'check11.npz',W/'check11.mp4'),(11,2160,W/'final11.npz',W/'final11.mp4'),(11,5400,W/'visnew.npz',O/'visual_input.mp4')]
def run():
    torch.set_num_threads(3)
    rows=[]
    def test(group,k,f,t,z,box,vis,stride):
        ys=[previous(z,box,stride),infer(z,box,vis,stride,'matched'),infer(z,box,vis,stride),infer(z,box,vis[::-1].copy(),stride)]
        for mode,y in zip(('previous','matched','visual','reverse'),ys):
            y=-y
            rows.append([group,k,f,mode,len(y),np.abs(t-y).mean(),np.ptp(t),np.ptp(y),np.mean(abs(np.diff(y-t))),abs(np.ptp(t)-np.ptp(y))])
        if stride==4:
            print(f,np.round([r[5] for r in rows[-4:]],3),flush=True)
            np.savetxt(HERE/f'visual_{f}.csv',np.c_[np.arange(f,f+len(t)),t,-np.stack(ys,axis=1)],delimiter=',',header='frame,vmd_x,previous_x,matched_x,visual_x,reversed_features_x',comments='')
    for k,f,path,src in clips:
        a=np.load(path)
        v=tokens(video(src,a['crops'])[:,:,:,::-1].copy())
        t=-target(k,np.arange(f,f+180),0)[0][:,2]
        test('new' if f==5400 else 'auto',k,f,t,a['points'],a['box'],v,4)
    for j in range(8):
        for v in range(2):
            a=np.load(W/f'multi/11_{j}_{v}.npz')
            d=a['xy'][:,-1];t=-(d-d[0])/.105
            test('view'+str(v),11,a['frames'][0],t,a['z'],a['xy'][:,34:37],a['features'],1)
    for group in ('auto','view','new'):
        for mode in ('previous','matched','visual','reverse'):
            r=[x[5:] for x in rows if x[0].startswith(group) and x[3]==mode]
            print(group,mode,np.mean(r,0).round(3))
    with open(HERE/'visual_depth_metrics.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow(['set','id','frame','mode','n','mae','span_ref','span_pred','delta_mae','span_abs_error']);w.writerows(rows)
if __name__=='__main__':run()
