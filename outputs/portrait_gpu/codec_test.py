from clips import *
import subprocess,time,csv
def test():
    # 16 clips, four portrait samples per coded frame. No resizing.
    a=np.stack([frames(c) for c in jobs[16:32]])
    raw=a.reshape(4,2,2,100,256,144,3).transpose(0,3,1,4,2,5,6).reshape(400,512,288,3)
    blob=raw.tobytes()
    rows=[]
    for enc in ['h264','hevc','av1','hevc444']:
        codec=enc.replace('444','')
        f=W/(enc+'.mkv')
        opts=['-pix_fmt','yuv420p','-rc','constqp','-qp','18'] if enc!='hevc444' else ['-pix_fmt','yuv444p','-tune','lossless','-rc','constqp','-qp','0']
        t=time.perf_counter()
        try:
            subprocess.run(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','288x512','-r','30','-i','-','-c:v',codec+'_nvenc','-preset','p4','-g','100',*opts,str(f)],input=blob,check=True)
            et=time.perf_counter()-t;t=time.perf_counter()
            buf=subprocess.check_output(['ffmpeg','-loglevel','error','-hwaccel','cuda','-c:v',codec+'_cuvid','-i',str(f),'-pix_fmt','bgr24','-f','rawvideo','-'])
            dt=time.perf_counter()-t
            back=np.frombuffer(buf,np.uint8).reshape(raw.shape)
            mse=0;mae=0
            for b,d in zip(raw,back):
                e=b.astype(np.float32)-d
                mse+=np.mean(e**2);mae+=np.abs(e).mean()
            row=[enc,1600,round(1600/et),round(1600/dt),round(f.stat().st_size/1e6,3),round(float(mae/400),4),round(float(10*np.log10(255**2/(mse/400))),2)]
            print(row,flush=True);rows.append(row)
        except subprocess.CalledProcessError:print('unsupported',enc,flush=True)
    with open(H/'codecs.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow('codec frames encode_fps decode_fps MB pixel_mae psnr_db'.split());w.writerows(rows)
if __name__=='__main__':test()
