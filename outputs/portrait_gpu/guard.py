from clips import *
import subprocess
pending=jobs
for it in range(5):
    bad=[]
    for c in pending:
        a=frames(c)
        edge=np.concatenate((a[:,0],a[:,-1],a[:,:,0],a[:,:,-1]),1)
        if (np.ptp(edge,axis=0)>6).any():bad.append(c)
    print(it,len(bad),flush=True)
    if not bad:break
    for c in bad:
        c['span']*=1.1
        c['fov']=float(np.rad2deg(2*np.arctan(c['span']/(2*c['distance']))))
    (W/'update.json').write_text(json.dumps(bad))
    js=(W.parent/'portrait_worker.cjs').read_text().replace('../outputs/portrait_gpu/jobs.json','portrait_gpu/update.json').replace("if(fs.existsSync(f+'.png'))continue","")
    (W/'retry.cjs').write_text(js)
    subprocess.run(['node','portrait_gpu/retry.cjs','portrait'],cwd=W.parent,check=True)
    (H/'jobs.json').write_text(json.dumps(jobs,indent=1))
    pending=bad
else:raise RuntimeError('Still clipped')
print('verified',len(jobs))
