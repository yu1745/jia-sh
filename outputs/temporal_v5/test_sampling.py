"""Checks on time coordinates independent of feature values and model quality."""
from sampling import plan,np,lab,D,L,recipes,trainrows
def test_layouts():
    for k,shape in zip('ABCD',[(12,10),(12,10),(6,20),(4,32)]):
        ix=plan(k)
        assert ix.shape==shape
        assert np.all(np.diff(ix,axis=-1)==(6 if k=='A' else 1))
        assert np.array_equal(np.unique(ix),np.arange(120))
        visits=np.bincount(ix.flatten())
        assert (visits==2).sum()==(8 if k=='D' else 0)
        assert visits.max()<=2
        first=np.array([np.flatnonzero(ix.flatten()==i)[0] for i in range(120)])
        last=np.array([np.flatnonzero(ix.flatten()==i)[-1] for i in range(120)])
        timestamp=(2*ix.flatten()+.5)
        pooled=((timestamp[first]+timestamp[last])/2).reshape(60,2).mean(-1)
        assert np.array_equal(pooled,np.arange(60)*4+1.5)
    assert np.array_equal(plan('A').flatten(),np.arange(120).reshape(-1,10,6).transpose(0,2,1).ravel())
    assert len(set(lab['ids'][D:L]))==65
    assert not set(lab['ids'][D:L])&{recipes[i]['id'] for i in trainrows}
if __name__=='__main__':
    test_layouts()
    print('Four layouts OK, 240 frames covered, 60 identical output centers, held-out dance IDs disjoint.')

