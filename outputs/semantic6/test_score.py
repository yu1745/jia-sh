import unittest
from score import *

cfg=config()

def rest():
    j=np.zeros((121,17,3))
    j[:,11:13]=[[.10,1,0],[-.10,1,0]]
    j[:,13:15]=[[.10,.5,0],[-.10,.5,0]]
    j[:,15:17]=[[.10,0,0],[-.10,0,0]]
    j[:,5:7]=[[.2,1.5,-.066],[-.2,1.5,-.066]]
    j[:,7:9]=j[:,5:7]-[0,.25,0]
    j[:,9:11]=j[:,7:9]-[0,.25,0]
    j[:,4]=[0,1.4,-.02]
    j[:,3]=[0,1.56,-.072]
    return j

t=np.arange(121)
pulse=np.exp(-((t-60)/8)**2)
def yaw(j,deg):
    a=np.deg2rad(np.broadcast_to(deg,(len(j),)))[:,None]
    out=j.copy()
    out[:,:,0]=np.cos(a)*j[:,:,0]+np.sin(a)*j[:,:,2]
    out[:,:,2]=-np.sin(a)*j[:,:,0]+np.cos(a)*j[:,:,2]
    return out

class Tests(unittest.TestCase):
    def test_idle_translation_scale(self):
        j=rest()
        np.testing.assert_allclose(score(j,cfg)['axes'],0,atol=.00001)
        j[:,:11,0]+=.16*pulse[:,None]
        np.testing.assert_allclose(score(j,cfg)['axes'],score(j*1.6+[3,4,5],cfg)['axes'],atol=1e-5)
    def test_left_right(self):
        j=rest()
        j[:,:11,0]+=.16*pulse[:,None]
        left=score(j,cfg)['axes'][60]
        self.assertGreater(left[1],.60)
        self.assertLess(left[3],-15)
        j[:,:11,0]-=.32*pulse[:,None]
        right=score(j,cfg)['axes'][60]
        np.testing.assert_allclose(left,-right,atol=.001)
        self.assertGreater(score(yaw(j,180),cfg)['axes'][60,1],.60)
    def test_hip_and_reach(self):
        j=rest()
        j[:,11:13,0]+=.24*pulse[:,None]
        r=score(j,cfg)
        self.assertGreater(r['axes'][60,1],.35)
        self.assertLess(abs(r['strength'][60,0]),.05)
        j=rest()
        j[:,:11,0]+=.155*pulse[:,None]
        j[:,7]=j[:,5]+[.25,0,0]
        j[:,9]=j[:,5]+[.50,0,0]
        self.assertGreater(score(j,cfg)['strength'][60,1],.9)
    def test_squat_vs_kick(self):
        j=rest()
        j[:,13,2]=.5
        self.assertAlmostEqual(score(j,cfg)['axes'][60,2],0)
        j[:,:13,1]-=.40
        j[:,13:15,1]=.3
        j[:,13:15,2]=.4
        self.assertLess(score(j,cfg)['axes'][60,2],-.8)
    def test_bow_and_arch(self):
        for sign in (-1,1):
            j=rest()
            j[:,5:7,2]=.43*sign
            j[:,5:7,1]=1.25
            x=score(j,cfg)['axes'][60]
            self.assertGreater(sign*x[4],50)
            self.assertLess(x[2],-.2)
    def test_chest_front(self):
        j=rest()
        j[:,4,2]+=.08*pulse
        x=score(j,cfg)['axes'][60]
        self.assertGreater(x[0],.45)
        self.assertLess(x[4],-9)
    def test_yaw_and_twist(self):
        j=rest()
        j[:,:11]=yaw(j[:,:11],45)
        self.assertGreater(score(j,cfg)['axes'][60,5],35)
        r=score(yaw(rest(),np.linspace(0,400,121)),cfg)
        self.assertGreater(r['axes'][-1,5],390)
        self.assertLess(abs(np.diff(r['axes'][:,5])).max(),4)
    def test_jump(self):
        j=rest()
        j[:,:,1]+=.31*pulse[:,None]
        j[:,:,0]+=.85*smoothstep(t,48,72)[:,None]
        x=score(j,cfg)['axes'][60]
        self.assertGreater(x[2],.55)
        self.assertGreater(x[1],.7)
    def test_manual(self):
        r=score(rest(),cfg,overrides=[dict(rule='chest_side',frames=[30,90],value=-.5)])
        self.assertAlmostEqual(r['axes'][60,1],-.39)

if __name__=='__main__':unittest.main()
