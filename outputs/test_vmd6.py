import unittest
import numpy as np
from vmd6 import KEY, extract, ease
from struct import pack

def motion(*keys):
    return b'Vocaloid Motion Data 0002'.ljust(50,b'\0')+pack('<I',len(keys))+b''.join(keys)

def key(name,frame=0,yaw=0,p=(0,0,0),axis=1):
    a=np.deg2rad(yaw/2)
    return KEY.pack(name.encode('cp932'),frame,*p,*(np.eye(3)[axis]*np.sin(a)),np.cos(a),
                    bytes([20]*8+[107]*8)*4)

class Test(unittest.TestCase):
    def test_return(self):
        from vmd6 import displacement
        x=np.arange(3601,dtype=float)
        p=np.column_stack([x,-np.minimum(x,1),x*0])
        a=displacement(p)
        r=a['position_return']
        self.assertTrue(np.all(r[::900,0]==0))
        self.assertTrue(np.all(r[900:,1]==0))
        self.assertTrue(np.all(r[:,2]==0))
        self.assertTrue(np.max(abs(r))<=1)
        self.assertTrue(np.all(r[[0,-1]]==0))
        np.testing.assert_allclose(a['position_norm']*a['position_scale'],p)

    def test_blend(self):
        data=motion(key('下半身',yaw=10),key('上半身',yaw=40),key('上半身２',yaw=20))
        for w,angle in [(0,10),(.6,40),(1,60)]:
            np.testing.assert_allclose(extract(data,w)[0]['angles_deg'],[[0,angle,0]],atol=1e-5)
    def test_wrap(self):
        data=motion(key('上半身',0,170),key('上半身',2,-170))
        np.testing.assert_allclose(extract(data)[0]['angles_deg'][:,1],[170,180,190],atol=1e-5)
    def test_translation(self):
        data=motion(key('全ての親',yaw=90),key('センター',p=(1,1,1)),key('センター',2,p=(3,1,1)),
                    key('グルーブ'),key('グルーブ',2,p=(0,4,0)))
        np.testing.assert_allclose(extract(data)[0]['position'],[[0,0,0],[0,2,-1],[0,4,-2]],atol=1e-5)
    def test_axes(self):
        for k in range(3):
            result=extract(motion(key('下半身',yaw=-30,axis=k)))[0]
            np.testing.assert_allclose(result['angles_deg'][0],-30*np.eye(3)[k],atol=1e-5)
    def test_bezier(self):
        c=np.array([[[0]*4,[0]*4,[127]*4,[0]*4]])
        np.testing.assert_allclose(ease(np.array([[.5]]),c),.125,atol=1e-6)
    def test_invalid(self):
        for data in (b'',motion(key('頭')),motion(key('下半身'))[:-1]):
            with self.assertRaises(ValueError): extract(data)
if __name__=='__main__': unittest.main()
