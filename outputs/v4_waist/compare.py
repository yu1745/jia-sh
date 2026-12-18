import numpy as np,cv2 as cv,subprocess
from pathlib import Path
p=Path('cache/v4_waist')
q=np.loadtxt('outputs/v4_waist/quarantine.csv',delimiter=',')
for a in np.split(q,[1196,1238]):print(len(a),((a[:,2]>0)|(a[:,3]>=10)).sum(),flush=True)
proc=subprocess.Popen('ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 896x816 -r 30 -i - -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p outputs/v4_waist/ik_compare.mp4'.split(),stdin=subprocess.PIPE)
for i in [13,18,20,25,26]:
 x,y=[np.load(p/f'{k}{i}.npy','r') for k in ('krgb','fixed')]
 im=np.zeros((816,896,3),'u1')
 cv.putText(im,f'#{i}   BEFORE                         AFTER',(20,34),0,.92,(255,255,255),2)
 for a,b in zip(x,y):
  im[48:]=cv.resize(np.hstack([a,b]),(896,768));proc.stdin.write(im.tobytes())
proc.stdin.close();assert proc.wait()==0
