import sys
import cv2 as cv
import numpy as np
from pathlib import Path
sys.path.insert(0,'outputs/manual_audit')
from frames import SOURCES,ROOT,TEMP
cv.setNumThreads(1)
for k,starts in {'second':[90,500,1048,1573,1602,1900],'first':[55,1090,2310],'wide':[590,960,1165,2293,2899,3205],'occlusion':[2525,2861,3180]}.items():
    src,w,h=SOURCES[k]
    video=cv.VideoCapture(str(ROOT/src),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,2])
    for start in starts:
        video.set(cv.CAP_PROP_POS_FRAMES,start)
        cells=[]
        for i in range(32):
            ok,fr=video.read()
            if k in ('first','second'):
                img=fr[65:520]
                shape=(122,116)
            elif k=='wide':
                img=fr[85:600,435:1101]
                shape=(153,118)
            else:
                img=fr[58:432,189:663]
                shape=(153,121)
            cell=cv.resize(img,shape,interpolation=cv.INTER_AREA)
            cell=cv.copyMakeBorder(cell,0,16,0,1,cv.BORDER_CONSTANT,value=(12,12,12))
            cv.putText(cell,str(start+i),(3,len(cell)-3),cv.FONT_HERSHEY_SIMPLEX,.45,(239,241,245),1,cv.LINE_AA)
            cells.append(cell)
        out=TEMP/f'y_{k}_{start}.jpg'
        grid=np.vstack([np.hstack(cells[i:i+8]) for i in range(0,len(cells),8)])
        assert cv.imwrite(str(out),grid,[cv.IMWRITE_JPEG_QUALITY,94])
        print(out.name,flush=True)
    video.release()
