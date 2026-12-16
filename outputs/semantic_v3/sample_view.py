"""Visualize real V3 training rows, offline supervision and the trained model on its own inputs."""
from pathlib import Path
import numpy as np, cv2,sys,json,subprocess
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent
S=H.parents[1]/'work/semantic_v3/samples'
O=H/'samples'
W=S.parents[1]
rows=json.loads((O/'index.json').read_text(encoding='utf8'))
cv2.setNumThreads(1)
bg=(12,20,32);panel=(21,34,49);ink=(239,245,251);low=(160,181,200)
orange=(255,185,92);mint=(72,227,195);grid=(50,72,93);blue=(134,184,255)
def text(draw,x,y,value,color=ink,size=20,bold=False):
    f=ImageFont.truetype('C:/Windows/Fonts/'+('msyhbd' if bold else 'msyh')+'.ttc',size)
    draw.text((x,y),value,font=f,anchor='lm',fill=color)
def mono(pic,x,y,value,col=ink,size=.64):
    cv2.putText(pic,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,col,1,cv2.LINE_AA)
def rig(row):
    c=row['recipe'];f=c['start']
    raw=np.memmap(W/f"sixh/motion/{c['id']}.raw",'f','r').reshape(-1,87)[f:f+240].copy()
    for i in [10,53,80]:raw[:,i:i+3]-=np.array(c['delta'])/.105
    out=subprocess.run(['node',str(H.parent/'motion/rig.cjs'),'--stdio',row['person']],input=raw.tobytes(),stdout=subprocess.PIPE,check=True)
    j=np.frombuffer(out.stdout,'<f4').reshape(240,17,3)
    # Right-handed camera looking along -Z. rig.cjs exports flipped depth.
    co,si=np.cos(c['theta']),np.sin(c['theta'])
    x,y,z=j.transpose(2,0,1)
    d=c['distance']-x*si+z*co
    scale=192/np.tan(np.radians(c['fov'])/2)
    assert c['height']==c['aim'] and d.min()>0 and not c.get('shift')
    xy=np.stack([112+(x*co+z*si-c['offset'])*scale/d,192-(y-c['height'])*scale/d],-1)
    # Top-down shoulder and pelvis axes in the camera frame.
    lines=[]
    for i in [5,11]:
        vec=j[:,i]-j[:,i+1]
        lines.append(np.arctan2(vec[:,2],vec[:,0])-c['theta'])
    return xy,np.stack(lines,1)
def focus(mask):
    f=np.flatnonzero(mask)
    return int(f[len(f)//2]) if len(f) else 120
def base(k,r,trace):
    im=Image.new('RGB',(1440,810),bg);d=ImageDraw.Draw(im)
    d.rectangle((434,88,1419,784),fill=panel)
    text(d,23,42,'%02d / 10'%(k+1),mint,24,True)
    text(d,165,42,r['title'],ink,25,True)
    text(d,640,43,f"训练行  {r['row']}      动作  {r['motion']}      人体  {r['person']}",low,18)
    text(d,23,779,'原画    224 × 384    /    30 fps',low,18)
    text(d,462,123,'躯干放大',ink,20,True)
    text(d,607,123,'肩线',blue,17,True);text(d,674,123,'胯线',orange,17,True)
    text(d,460,578,'俯视朝向',ink,18,True)
    text(d,460,612,'肩',blue,18,True);text(d,460,645,'胯',orange,18,True)
    text(d,460,741,'视图下方为相机方向',low,16)
    text(d,808,123,'动作强度',ink,20,True)
    text(d,994,123,'训练标签',orange,18,True);text(d,1100,123,'V3 预测',mint,18,True)
    text(d,1270,123,'整窗 8 秒',low,17)
    for i,key in enumerate(['水平扭胯','扭胸','侧送胯','低位','屈膝律动']):
        text(d,808,181+108*i,key,ink,18,True)
    text(d,808,741,'浅色区间按评分器筛选，随机样本不设区间',low,16)
    pic=np.array(im)
    xx=np.rint(np.linspace(946,1390,240)).astype('i')
    for j,key in enumerate([13,7,2,3,20]):
        mid=204+108*j
        for t in (np.flatnonzero(trace['mask']) if k<8 else []):
            pic[mid-44:mid+45,xx[t]:xx[t]+2]=(34,53,72)
        for h in [-42,0,42]:cv2.line(pic,(946,mid+h),(1390,mid+h),grid if h else (78,101,123),1)
        for z,col in [('gt',orange),('q',mint)]:
            v=trace[z][:,key]
            pts=np.stack([xx,np.rint(mid-42*v).astype('i')],1)
            cv2.polylines(pic,[pts],False,col,2,cv2.LINE_AA)
    for i in range(0,9,2):mono(pic,942+i*55,699,str(i)+'s',low,.51)
    return pic,xx
def draw(t,frm,xy,phase,plate,xx,gt,q):
    pic=plate.copy()
    pic[89:761,20:412]=cv2.resize(frm,(392,672),interpolation=cv2.INTER_CUBIC)
    mono(pic,1223,50,'%.2f s  %03d/240'%(t/30,t+1),ink,.65)
    a=xy[[5,6,11,12]]
    mid=a.mean(0)
    # Diagnostic crop follows torso, only the left-hand image is the unmodified framing.
    mat=np.float32([[4,0,148-4*mid[0]],[0,4,191-4*mid[1]]])
    roi=cv2.warpAffine(frm,mat,(296,382),flags=cv2.INTER_CUBIC,borderValue=bg)
    pts=np.rint((a-mid)*4+[148,191]).astype('i')
    for i,c in enumerate([blue,orange]):
        p,r=pts[2*i:2*i+2]
        cv2.line(roi,p,r,bg,5,cv2.LINE_AA);cv2.line(roi,p,r,c,2,cv2.LINE_AA)
        for u in [p,r]:cv2.circle(roi,u,4,c,-1,cv2.LINE_AA)
        cx,cy=646,637
        cv2.circle(pic,(cx,cy),70,grid,1,cv2.LINE_AA)
        ang=phase[i]
        end=(cx+round(np.sin(ang)*(67-12*i)),cy+round(np.cos(ang)*(67-12*i)))
        cv2.arrowedLine(pic,(cx,cy),end,c,3,cv2.LINE_AA,tipLength=.23)
        mono(pic,490,619+33*i,'%+4d'%round((np.degrees(ang)+180)%360-180),c,.57)
    pic[157:539,459:755]=roi
    cv2.line(pic,(xx[t],153),(xx[t],684),ink,1)
    for j,key in enumerate([13,7,2,3,20]):
        mid=204+108*j
        for z,c,k in [(gt,orange,0),(q,mint,1)]:
            v=z[key]
            mono(pic,809+k*66,mid+13,'%+.2f'%v,c,.55)
            cv2.circle(pic,(xx[t],round(mid-42*v)),4,c,-1,cv2.LINE_AA)
    return pic
def writer(name,width,height):
    return subprocess.Popen(['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-s',f'{width}x{height}','-pix_fmt','rgb24','-r','30','-i','-','-an','-c:v','h264_nvenc','-preset','p5','-cq','15','-b:v','0','-g','30','-pix_fmt','yuv420p','-movflags','+faststart',str(O/name)],stdin=subprocess.PIPE)
def build(preview=False):
    board=Image.new('RGB',(1210,922),bg)
    d=ImageDraw.Draw(board)
    text(d,25,33,'V3    /    训练窗口抽样',ink,26,True)
    text(d,783,34,'8 个定向样本   +   2 个随机样本',low,19)
    if not preview:
        w=writer('review.mp4',1440,810)
        raw=writer('clean.mp4',448,768)
    for k,r in enumerate(rows):
        i=r['row']
        rgb=np.load(S/f'{i}.npy',mmap_mode='r')
        trace=dict(np.load(S/f'{i}_trace.npz'))
        u=focus(trace['mask'])
        a=13+240*(k%5);b=64+425*(k//5)
        board.paste(Image.fromarray(rgb[u]),(a,b))
        text(d,a+2,b+402,'%02d   '%(k+1)+r['title'],ink,15,True)
        xy,phase=rig(r)
        plate,xx=base(k,r,trace)
        for t in ([u] if preview else range(240)):
            pic=draw(t,rgb[t],xy[t],phase[t],plate,xx,trace['gt'][t],trace['q'][t])
            if t==u:cv2.imwrite(str(S/f'check{k}.jpg'),pic[:,:,::-1])
            if not preview:
                w.stdin.write(pic.tobytes())
                raw.stdin.write(cv2.resize(rgb[t],(448,768),interpolation=cv2.INTER_CUBIC).tobytes())
        print(k,i)
    board.save(O/'gallery.png')
    if not preview:
        for p in (w,raw):
            p.stdin.close();assert p.wait()==0
if __name__=='__main__':build('preview' in sys.argv)
