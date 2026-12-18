"""Run with the project Python from any directory."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'outputs'))
import vmd6 as v

def test_foot_ik():
    ident=np.array([[0.,0.,0.,1.]])
    yaw=np.array([[0.,1.,0.,1.]])/np.sqrt(2.)
    zero=np.zeros((1,3))
    bind=np.array([1.,2.,3.])
    tracks={'左足IK':(np.array([[2.,1.,1.]]),ident)}
    def check(pos,rot):
        p,r=v.world_foot_ik(lambda k:tracks.get(k,(zero,ident)),'左',bind)
        np.testing.assert_allclose(p,[pos],atol=1e-6)
        np.testing.assert_allclose(r,rot,atol=1e-6)
    check([2,1,1],ident)
    tracks['センター']=(np.ones((1,3)),yaw)
    check([2,1,1],ident)
    tracks[v.ROOT[0]]=(np.array([[1.,2.,3.]]),ident)
    check([3,3,4],ident)
    tracks[v.ROOT[0]]=(zero,yaw)
    check([3,1,-6],yaw)
    tracks['左足IK親']=(np.array([[0.,1.,0.]]),yaw)
    check([0,2,-5],np.array([[0.,1.,0.,0.]]))

if __name__=='__main__':
    test_foot_ik()
    print('OK')
