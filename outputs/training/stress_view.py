from render_real import *
folder=w/'stress'
modes=[(0,0),(0,1),(1,0),(1,1)]
names=['原服装','原服装 + 遮挡','近黑同色服装','近黑同色 + 遮挡']
pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1560x790','-r','30','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-preset','veryfast','-crf','16','-movflags','+faststart',str(o/'stress.mp4')],stdin=subprocess.PIPE)
for f in (300,1800,3960):
    clips=[]
    for d,m in modes:
        x=np.load(folder/f'{f}_{d}_{m}.npz');clips.append(dict(x))
    truth=clips[0]['truth']
    for i in range(100):
        im=Image.new('RGB',(1560,790),bg)
        dr=ImageDraw.Draw(im)
        def label(x,y,t,c=white,n=23,b=False,a='lm'):
            dr.text((x,y),t,font=font(n,b),anchor=a,fill=c)
        label(34,45,'全身动作  /  衣服颜色与局部遮挡',white,30,True)
        label(1525,45,'15.vmd    /    第 '+str(f+i)+' 帧    /    30 FPS',muted,21,False,'rm')
        for k,((d,m),a) in enumerate(zip(modes,clips)):
            x=25+k*382
            label(x+181,106,names[k],teal if k==0 else white,24,True,'mm')
            # Same framing for every condition. Crop only for display.
            frame=cv2.imread(str(folder/f'{f}_{d}_{m}_{i}.jpg'))
            cx,cy,L=map(int,clips[0]['c'][i])
            cx=np.clip(cx,180,588);cy=np.clip(cy,215,553)
            im.paste(Image.fromarray(frame[cy-215:cy+215,cx-180:cx+180]),(x,136))
            for j,(key,val,unit) in enumerate([('髋点得分',a['z'][i,11:13,2].mean(),''),('前后绝对误差',abs(a['y'][i,0]-truth[i,0]),' MMD'),('旋转误差',a['err'][i],'°')]):
                label(x+12,599+j*47,key,muted,20)
                label(x+348,599+j*47,f'{val:.2f}'+unit,white,22,True,'rm')
        label(30,754,'同一动作、人物和机位   ·   遮挡物从腰胯前方横穿   ·   模型读取完整画面，展示时统一放大',muted,20)
        pipe.stdin.write(im.tobytes())
        if f==300 and i==50:cv2.imwrite(str(o/'stress.jpg'),np.asarray(im))
pipe.stdin.close();assert pipe.wait()==0
