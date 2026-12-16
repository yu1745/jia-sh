import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from attributes import extract,SMPL22
from extract import CACHE, W, O, vmd, mocap
from tempfile import TemporaryDirectory
from pathlib import Path

def standing(n=4):
    return np.tile(np.array([[.2,1.5,0],[-.2,1.5,0],[.2,1.2,0],[-.2,1.2,0],
        [.2,.9,0],[-.2,.9,0],[.1,1,0],[-.1,1,0],[.1,.5,0],[-.1,.5,0],
        [.1,0,0],[-.1,0,0]],float),(n,1,1))

def get(r,k,table='state'):
    return r[table][:,list(r['names']).index(k)]

class TestAttributes(unittest.TestCase):
    def test_motion(self):
        j=standing()
        j[1,:6]+=np.array([0.,-.25,np.sqrt(3)/4])
        j[2,10:]=j[2,8:10]-[0,0,.5]
        j[3,8:10]=j[3,6:8]+[[.5,-.5,0],[-.5,-.5,0]]
        r=extract(j,30)
        for k,expected in [('bend',[0,60,0,0]),('both_knees',[0,0,90,90]),('leg_spread',[0,0,0,90])]:
            np.testing.assert_allclose(np.degrees(get(r,k)),expected,atol=.0001)
    def test_yaw_and_wrap(self):
        rot=Rotation.from_euler('y',[[0],[179],[-179],[180]],degrees=True).as_matrix()
        r=extract(standing()@rot.transpose(0,2,1),30,waist=rot)
        self.assertAlmostEqual(get(r,'hip_heading_cos')[-1],-1)
        self.assertAlmostEqual(get(r,'hip_heading_cos')[0],1)
        for k in ('hip_heading_sin','waist_yaw_sin'):
            self.assertLess(abs(get(r,k,'speed')[2]),1.06)
        self.assertFalse(r['valid'][:,r['groups']=='relative'][:,5:].any())
    def test_relative(self):
        rot=Rotation.from_euler('YXZ',[[30,20,-10]]*4,degrees=True).as_matrix()
        r=extract(standing(),30,waist=rot)
        np.testing.assert_allclose(get(r,'waist_pitch'),np.deg2rad(20),atol=1e-6)
        np.testing.assert_allclose(get(r,'waist_roll_sin'),np.sin(np.deg2rad(-10)),atol=1e-6)
        np.testing.assert_allclose(get(r,'waist_yaw_sin'),.5,atol=1e-6)
    def test_gap_and_dropout(self):
        j=standing()
        j[1,10]=np.nan
        j[3,6]=j[3,7]
        r=extract(j,24,frame=[0,1,2,8])
        self.assertTrue(np.isfinite(r['state']).all())
        self.assertFalse(get(r,'left_knee','valid')[1])
        self.assertTrue(get(r,'right_knee','valid')[1])
        self.assertFalse(get(r,'left_knee','speed_valid')[2])
        self.assertFalse(r['speed_valid'][-1].any())
        self.assertFalse(get(r,'hip_heading_cos','valid')[-1])
    def test_smpl22(self):
        with TemporaryDirectory() as d:
            j=np.zeros((4,22,3))
            j[:,SMPL22]=standing()
            f=Path(d)/'data.npz'
            np.savez(f,joints=j,fps=60.)
            np.testing.assert_array_equal(mocap(f)['state'],extract(standing(),60)['state'])
    def test_vmd_cache(self):
        r=vmd(O/'samples/1.vmd','01')
        with np.load(CACHE/'1.npz') as b:
            np.testing.assert_allclose(b['state'],r['state'][b['frame']],atol=1e-6)
    def test_invariance(self):
        j=np.fromfile(W/'scale10k/1.bin','f').reshape(-1,17,3)[:,5:]*[1.,1.,-1.]
        shift=np.random.default_rng(42).normal(size=(len(j),1,3)).cumsum(0)
        rot=Rotation.from_euler('y',np.linspace(0,12,len(j))[:,None]).as_matrix()
        r=extract(j,30)
        for name,x in [('XYZ',j+shift),('scale',1.8*j),('yaw',j@rot.transpose(0,2,1))]:
            b=extract(x,30)
            ok=(r['groups']!='view') if name=='yaw' else np.ones(len(r['groups']),bool)
            for key in ('state','speed'):
                err=abs(b[key][:,ok]-r[key][:,ok]).max()
                print(name,key,'max error',err)
                self.assertLess(err,1e-4)
            np.testing.assert_array_equal(b['valid'][:,ok],r['valid'][:,ok])

if __name__=='__main__': unittest.main()
