"""Build common and task-specific labels in the actual rendered camera coordinate system."""
from dataset import *
from scipy.ndimage import gaussian_filter1d
def main():
    g=np.empty((n,240,36),'f')
    truth=np.empty((n,240,40),'f')
    truth[:L]=lab['labels']
    quality=np.ones((n,240,1),'f')
    quality[:N]=np.load(W/'v4_data_audit/weights.npy').min(-1,keepdims=True)
    wt=np.load(W/'v4_data_audit/extra_weights.npy')
    extra={k:dict(np.load(V/f'{k}.npz')) for k in ('extra','back','sides')}
    physical=np.empty((n,240,7),'f')
    for i,c in enumerate(recipes):
        k=source[i];key=keys[i]
        if i<L:
            with np.load(W/f'semantic_v4/rig/{k}.npz') as data:
                assert data['avatar']==c['wear']
                start=int(data['offset']);j=data['j'][start:start+240].astype(float)
        else:
            e=extra[key]
            truth[i]=e['labels'][k]
            original=k if key=='extra' else e['source'][k]
            assert extra['extra']['ids'][original]==c['id']
            j=extra['extra']['j'][original].astype(float)
            quality[i]=wt[original].min(-1,keepdims=True)
        a=c['theta'];co,si=np.cos(a),np.sin(a)
        j=j@np.array([[co,0,si],[0,1,0],[-si,0,co]])
        hip=j[:,11:13].mean(1)
        g[i]=(j[:,5:]-hip[:,None]).reshape(240,36)
        line=gaussian_filter1d(j[:,11]-j[:,12],1.55,axis=0,mode='nearest')
        yaw=np.unwrap(np.arctan2(-line[:,2],line[:,0]))
        axis=j[:,5:7].mean(1)-hip
        fwd=np.sin(yaw)*axis[:,0]+np.cos(yaw)*axis[:,2]
        side=np.cos(yaw)*axis[:,0]-np.sin(yaw)*axis[:,2]
        lean=np.arctan2(side,axis[:,1])
        bend=np.arctan2(fwd,axis[:,1])
        # Only physical heading is a common pretext target. Position and lean are reserved for frozen probes.
        physical[i]=np.column_stack([hip-hip[:1],lean,bend,np.sin(yaw),np.cos(yaw)])
    assert np.isfinite(physical).all() and np.isfinite(g).all() and np.isfinite(truth).all()
    np.savez(P/'targets.npz',xyz=g,truth=truth,physical=physical,quality=quality,ids=[c['id'] for c in recipes])
    print(n,g.std(),quality[trainrows].mean(),np.percentile(g[:N].std((0,1)),[0,50,100]))
if __name__=='__main__':main()
