from pathlib import Path
import numpy as np,csv,json
H=Path(__file__).resolve().parent
jobs=json.loads((H/'close.json').read_text())[16:48]
def summarize():
    rows=[];tracks=[]
    for group in ['far','near','paired','farOnPortrait','nearOnPortrait','pairedOnPortrait','portrait','wide']:
        for seed in [551,907,177]:
            file=H/f'{group}{seed}.npz'
            if not file.exists():continue
            d=np.load(file)
            g,p=d['gt'],d['pred']
            assert np.isfinite(p).all()
            r=np.arccos(np.clip(((d['ref']*d['rot']).sum((-1,-2))-1)/2,-1,1))*180/np.pi
            err=abs(g-p)*1000
            z=g[:,:,2];q=p[:,:,2]
            big=abs(z).mean(1)>=.15
            mask=abs(z)>=.15
            row=[group,seed,*err.mean((0,1)),err[big,:,2].mean(),err[~big,:,2].mean(),(q[mask]*z[mask]>0).mean(),abs(q[mask]).mean()/abs(z[mask]).mean(),r.mean()]
            rows.append(row)
            for i,c in enumerate(jobs):
                for f in range(25):tracks.append([group,seed,c['id'],c['seed'],c['start']+4*f,*g[i,f],*p[i,f],r[i,f]])
        groupdata=np.array([row[2:] for row in rows if row[0]==group])
        if len(groupdata):print('static mm',np.array([abs(z).mean(),abs(z[big]).mean(),abs(z[~big]).mean()])*1000,mask.sum());print(group,np.round(groupdata.mean(0),4),np.round(groupdata.std(0),4))
    print('static mm',np.array([abs(z).mean(),abs(z[big]).mean(),abs(z[~big]).mean()])*1000,mask.sum())
    for name,cols,values in [('scores','group seed x_mm y_mm depth_mm large_mm small_mm direction_ok amplitude_ratio rotation_deg',rows),('tracks','group seed vmd clip frame x_m y_m depth_m pred_x_m pred_y_m pred_depth_m rotation_error_deg',tracks)]:
        with open(H/(name+'.csv'),'w',newline='') as h:
            w=csv.writer(h);w.writerow(cols.split());w.writerows(values)
if __name__=='__main__':summarize()


