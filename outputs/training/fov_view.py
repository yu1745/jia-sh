from render_real import *
folder=w/'fixedfov'
cuts=[560,507,462,436,410]
names=['完整取景','下沿约在脚踝','下沿约在膝盖','下沿约在大腿','下沿约在髋部']
pipe=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1560x928','-r','30','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-preset','veryfast','-crf','16','-movflags','+faststart',str(o/'fixed_fov.mp4')],stdin=subprocess.PIPE)
purple=col('b99aff');amber=col('ffbd62')
for f,v in [(1500,1),(1500,0),(300,0),(3960,0)]:
    seq=[]
    for b in cuts:
        path=folder/f'{f}_{v}_{b}'
        d=np.load(path.with_suffix('.eval.npz'))
        seq.append((d['truth'][:,0],d['pred'][:,0],np.load(path.with_suffix('.adapted.npy'))))
    for i in range(180):
        im=Image.new('RGB',(1560,928),bg);dr=ImageDraw.Draw(im)
        def label(x,y,t,c=white,n=23,b=False,a='lm'):
            dr.text((x,y),t,font=font(n,b),anchor=a,fill=c)
        label(34,42,'固定机位  /  画面下沿与前后位移',white,30,True)
        label(1525,42,'15.vmd    /    '+('侧面' if v else '正面')+'    /    第 '+str(f+i)+' 帧',muted,21,False,'rm')
        frame=cv2.imread(str(w/'test15'/f'{f}_{v}_{f+i}.jpg'))
        for k,b in enumerate(cuts):
            x=32+k%3*505;y=91+k//3*412
            label(x,y+13,names[k],teal if not k else white,21,True)
            im.paste(Image.fromarray(frame[b-320:b,144:624]),(x,y+40))
            t,a,c=seq[k]
            label(x,y+382,'X 真值  %+.2f'%t[i],teal,18)
            label(x+164,y+382,'原版  %+.2f'%a[i],purple,18)
            label(x+325,y+382,'训练后  %+.2f'%c[i],amber,18)
        x,y=1042,516
        label(x,y,'下沿约在髋部  /  X 前后位移',white,21,True)
        t,a,c=seq[-1]
        for j,(s,color) in enumerate([('真值',teal),('原版',purple),('训练后',amber)]):
            label(x+15+j*148,y+49,s,color,19,True)
        vals=np.stack([t,a,c]);lo=vals.min();hi=vals.max()
        xx=np.linspace(x+56,x+466,180)
        for n in np.linspace(lo,hi,4):
            h=y+87+176*(hi-n)/(hi-lo)
            dr.line((x+56,h,x+466,h),fill=border,width=1)
            label(x+49,h,f'{n:.1f}',muted,14,False,'rm')
        for s,color in zip(vals,[teal,purple,amber]):
            yy=y+87+176*(hi-s)/(hi-lo)
            dr.line(list(zip(xx,yy)),fill=color,width=3)
            dr.ellipse((xx[i]-5,yy[i]-5,xx[i]+5,yy[i]+5),fill=color)
        dr.line((xx[i],y+83,xx[i],y+268),fill=white,width=1)
        label(x,y+309,'画面边界全程固定，按原动作自由出入画。',muted,19)
        label(x,y+345,'单位为 MMD，曲线按片段首帧对齐。',muted,19)
        pipe.stdin.write(im.tobytes())
        if f==1500 and v==1 and i==84:cv2.imwrite(str(o/'fixed_fov.jpg'),np.asarray(im))
pipe.stdin.close();assert pipe.wait()==0
