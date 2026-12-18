import bulk_hip as b
from bulk_cache import *
import csv,subprocess
used=set(int(r['id']) for r in csv.DictReader(open(report/'manifest.csv',encoding='utf-8-sig')))
used.update(int(lab['ids'][i]) for i in json.loads((H/'dual/overfit_each/rows.json').read_text()))
b.pool=np.array([i for i in b.pool if int(lab['ids'][i]) not in used])
assert len(b.pool)
print('extra arm sources',len(set(lab['ids'][b.pool])),flush=True)
folder=root/'held';folder.mkdir(exist_ok=True)
@torch.inference_mode()
def run():
 enc=reproduce.core();ren=Renderer(indoor=True)
 examples=[0,1,2,3,4,5,6,7]
 movie=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','672x624','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(report/'sample.mp4')],stdin=subprocess.PIPE)
 for i in range(64):
  c,a,y,m=make(4096+i)
  m['id']=int(c['id'])
  assert m['id'] not in used
  rgb=ren.render(c,data=a)
  x=reproduce.features_rgb(enc,rgb).cpu()[0].numpy()
  assert np.isfinite(x).all()
  np.savez(folder/f'{i}.npz',x=x,y=y,meta=json.dumps(m))
  if i%16==15:print(i+1,flush=True)
  if i in examples:
   for j,f in enumerate(rgb):
    img=np.zeros((624,672,3),'u1');img[:]=(22,32,46)
    img[:576,168:504]=cv.resize(f,(336,576))
    cv.putText(img,f'#{i+1}',(40,70),0,1,(255,255,255),2)
    cv.putText(img,'HIP',(523,68),0,.8,(130,220,210),2)
    cv.putText(img,f'{y[j]:+.2f}',(523,108),0,.8,(245,245,245),2)
    for v in [-.35,.35]:
     u=int(336+v*300);cv.line(img,(u,580),(u,615),(250,180,80),2)
    cv.rectangle(img,(336,589),(int(336+y[j]*300),607),(65,215,200),-1)
    movie.stdin.write(img.tobytes())
 movie.stdin.close();assert movie.wait()==0
if __name__=='__main__':run()
