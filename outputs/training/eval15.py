from multiview import target,HERE,W
from rtm_eval import six
import numpy as np,torch,csv,json
torch.set_num_threads(3)
def stats(a,b,A,B):
    e=abs(a[:,:3]-b[:,:3])
    rot=np.degrees(np.arccos(np.clip(((A*B).sum((1,2))-1)/2,-1,1)))
    return [*e.mean(0),rot.mean(),abs((a[:,5]-b[:,5]+180)%360-180).mean(),np.ptp(a[:,0]),np.ptp(b[:,0]),np.abs(np.diff(a[:,0]-b[:,0])).mean(),abs(a[:,0]).mean()]
def evaluate(ref=False):
    if ref:from temporal_ref import correct
    rows=[]
    for f in [300,1500,3000,4200]:
        for side in [0,1]:
            path=W/f'test15/{f}_{side}.npz'
            d=np.load(path)
            frames=np.arange(f,f+180)
            t,A=target(15,frames,side*np.pi/2)
            a=six(t,A);B=d['R'];b=six(d['xyz'],B)
            b[:,3:]-=360*np.round((b[0,3:]-a[0,3:])/360)
            for mode in ['frozen','reference'] if ref else ['frozen']:
                pred=b.copy()
                if mode=='reference':
                    pred[:,0],q,idx=correct(d['points'],d['box'],b[:,0],d['scores'])
                    np.savetxt(HERE/f'ref15_{f}_{side}.csv',np.c_[frames,a[:,0],b[:,0],pred[:,0],q,np.isin(np.arange(180),idx)],delimiter=',',header='frame,vmd_x,frozen_x,reference_x,quality,anchor',comments='')
                rows.append([f,side,mode,*stats(a,pred,A,B)])
    for mode in ['frozen','reference'] if ref else ['frozen']:
        for side in [0,1,None]:
            v=[r[3:] for r in rows if r[2]==mode and (side is None or r[1]==side)]
            print(mode,side,np.mean(v,0).round(3))
    with open(HERE/('ref15_metrics.csv' if ref else 'frozen15.csv'),'w',newline='') as h:
        w=csv.writer(h);w.writerow(['frame','side','mode','forward','lateral','height','rotation','yaw','true_span','pred_span','delta_mae','zero_mae']);w.writerows(rows)
if __name__=='__main__':
    import sys
    evaluate('--ref' in sys.argv)
