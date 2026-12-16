from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from render_real import *
a=np.load(w/'motion/demo.npz')
j,mask,e,t,p=[a[k] for k in ('j','mask','err','truth','pred')]
n=len(t)
orange=col('ffbc6b')
links=[(0,3),(3,4),(4,5),(4,6),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
def frame(i):
    img=np.full((840,1500,3),bg,np.uint8)
    labels=[]
    def label(x,y,s,c=white,size=20,b=False):
        labels.append(((x,y),s,c,size,b))
    label(38,40,'动作 Transformer',white,30,True)
    label(336,44,'8 段随机拼接   /   30 fps   /   三维关节噪声 12 mm',muted)
    label(1250,42,f'{i/30:05.2f} s   /   {n/30:.2f} s',teal,23,True)
    for y in [81,624]:line(img,(36,y),(1464,y),border)
    for x in [393,862]:line(img,(x,106),(x,598),grid)
    label(40,123,'01    骨骼输入',white,22,True)
    label(424,123,'02    ROS 六轴',white,22,True)
    label(892,123,'03    六轴曲线',white,22,True)
    label(1190,123,'白色  基准',white,17)
    label(1320,123,'彩色  预测',teal,17)
    body=j[i]-j[i,11:13].mean(0)
    uv=body@np.array([[.91,-.08],[0,-1],[.41,.17]])*198+[210,366]
    for l,r in links:line(img,uv[l],uv[r],border if mask[i] else teal,7)
    for k,q in enumerate(uv):dot(img,q,14 if k==0 else 4,muted if mask[i] else white)
    label(40,590,'姿态缺失 · 灰色仅作对照' if mask[i] else '17 个关节 · 跟随髋部',orange if mask[i] else muted,18)
    origin=np.array([626,370])
    for u in range(-4,5):
        for v in [0,1]:
            z=np.array([[u,-4,0],[u,4,0]])*30
            trace(img,origin+z[:,[v,1-v,2]]@P.T,border if not u else grid,1)
    def path(d):return origin+d[:,9:]@P.T*76
    for d,c in [(t,white),(p,teal)]:
        trace(img,path(d[max(i-75,0):i+1]),c)
    center=path(t[i:i+1])[0]
    for end in center+rotation(t[i,3:6])@P.T*110:
        line(img,center,end,white,2);dot(img,end,4,white)
    for q,s,c in axes(img,path(p[i:i+1])[0],rotation(p[i,3:6]),104):
        label(*q,s,c,18,True)
    label(424,590,f'旋转误差  {e[i]:.2f}°     /     位移归一化并回中',muted,18)
    x=np.arange(1006,1391,2)
    ix=i+np.arange(len(x))-96
    ok=(ix>=0)&(ix<n)
    for h,k in enumerate([9,10,11,3,4,5]):
        y=189+h*75
        c=colors[h%3]
        label(895,y,['X','Y','Z','Roll','Pitch','Yaw'][h],c,20,True)
        label(1400,y,f'{p[i,k]:.2f}' if h<3 else f'{p[i,k]:.0f}°',white,16)
        line(img,(x[0],y),(x[-1],y),grid)
        line(img,(1198,y-32),(1198,y+32),border)
        z=np.stack([d[ix[ok],k] for d in (t,p)])
        mid=0 if h<3 else (z.min()+z.max())/2
        scale=30/max(1 if h<3 else 15,abs(z-mid).max())
        for data,cc,width in zip(z,[white,c],[3,1]):
            trace(img,np.c_[x[ok],y-(data-mid)*scale],cc,width)
        dot(img,[1198,y-(p[i,k]-mid)*scale],4,c)
    label(40,663,'输入窗口',white,21,True)
    label(230,663,'4 秒   /   每格 4 帧   /   每路 30 个 Token',muted,18)
    label(1040,663,'橙色  姿态缺失      白框  当前时刻',orange,17)
    start=min(max(i//4-15,0),n//4-30)
    for h,s in enumerate(['姿态 Token','运动 Token']):
        y=719+h*59
        label(40,y,s)
        for l in range(30):
            k=(start+l)*4
            x=226+l*41
            c=colors[2] if h else (orange if mask[k] else teal)
            cv2.rectangle(img,(x,y-14),(x+31,y+14),c,-1)
            if k<=i<k+4:cv2.rectangle(img,(x-3,y-18),(x+34,y+18),white,2)
    im=Image.fromarray(img)
    d=ImageDraw.Draw(im)
    for pos,s,c,size,b in labels:d.text(pos,s,font=font(size,b),fill=c,anchor='lm')
    return im
cv2.imwrite(str(w/'motion/check.jpg'),cv2.resize(np.asarray(frame(68)),(1000,560)))
if 'preview' not in sys.argv:
    pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1500x840','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(o/'motion/demo.mp4')],stdin=subprocess.PIPE)
    for i in range(n):pipe.stdin.write(frame(i).tobytes())
    pipe.stdin.close()
    assert pipe.wait()==0
