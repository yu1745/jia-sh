import sys
import cv2 as cv
import numpy as np
from pathlib import Path
sys.path.insert(0,'outputs/manual_audit')
from frames import SOURCES,ROOT,TEMP
cv.setNumThreads(1)
for k in ('second','first','wide','occlusion'):
    src,w,h=SOURCES[k]
    video=cv.VideoCapture(str(ROOT/src),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,2])
    if not video.isOpened():
        video=cv.VideoCapture(str(ROOT/src))
    for start in ([0,16,32,52,60,76]+([84,92,100,108,116] if k in ['wide','occlusion'] else [])):
        video.set(cv.CAP_PROP_POS_FRAMES,start*30)
        cells=[]
        for i in range(240):
            if not video.grab():
                raise RuntimeError((k,start,i))
            if i%5: continue
            ok,fr=video.retrieve()
            if k in ('first','second'):
                img=fr[:605]
                shape=(116,146)
            elif k=='wide':
                img=fr[55:750,300:1236]
                shape=(160,119)
            else:
                img=fr[55:438,156:696]
                shape=(160,113)
            cell=cv.resize(img,shape,interpolation=cv.INTER_AREA)
            cell=cv.copyMakeBorder(cell,0,16,0,1,cv.BORDER_CONSTANT,value=(12,12,12))
            cv.putText(cell,str(start*30+i),(3,len(cell)-3),cv.FONT_HERSHEY_SIMPLEX,.45,(239,241,245),1,cv.LINE_AA)
            cells.append(cell)
        out=TEMP/f'x_{k}_{start}.jpg'
        grid=np.vstack([np.hstack(cells[i:i+8]) for i in range(0,len(cells),8)])
        assert cv.imwrite(str(out),grid,[cv.IMWRITE_JPEG_QUALITY,94])
        print(out.name,flush=True)
    video.release()
