"""Sample original RGB videos only. 8-second windows at six observations per second."""
from pathlib import Path
import cv2 as cv
import sys
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
TEMP=ROOT/'work'/'manual_audit'
SOURCES={
    'first':('outputs/BV1FyHX6zEUN_0330-0500.mp4',480,852),
    'second':('outputs/BV1FyHX6zEUN_0735-0900.mp4',480,852),
    'wide':('work/dino_new30.mp4',1536,864),
    'occlusion':('outputs/BV1rRhGekE4N.mp4',852,480)}
STARTS=(8,24,68,44)  # 44 s is a supplemental window chosen before viewing it.
def sheet(key,start,step=5,rows=6,cols=8,full=False):
    path,w,h=SOURCES[key]
    base=round(30*start)
    n=rows*cols*step
    # Seek to an exact decoded frame relative to the 30 Hz working source.
    cmd=['ffmpeg','-v','error','-threads','2','-ss',f'{base/30:.8f}','-i',str(ROOT/path),'-frames:v',str(n),
         '-pix_fmt','bgr24','-f','rawvideo','-']
    pipe=subprocess.Popen(cmd,stdout=subprocess.PIPE)
    tiles=[]
    for i in range(n):
        frame=np.frombuffer(pipe.stdout.read(w*h*3),np.uint8).reshape(h,w,3)
        if i%step: continue
        if not full and key=='wide': frame=frame[:,368:1168]
        if not full and key=='occlusion': frame=frame[:,156:696]
        hh,ww=frame.shape[:2]
        width=154 if w<h else 198 if not full else 270
        im=cv.resize(frame,(width,round(width*hh/ww)),interpolation=cv.INTER_AREA)
        tile=cv.copyMakeBorder(im,0,22,0,1,cv.BORDER_CONSTANT,value=(21,21,21))
        f=base+i
        cv.putText(tile,f'{f/30:.2f}  #{f}',(6,len(tile)-5),cv.FONT_HERSHEY_SIMPLEX,.46,(221,242,246),1,cv.LINE_AA)
        tiles.append(tile)
    pipe.stdout.close()
    assert pipe.wait()==0
    grid=np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)])
    TEMP.mkdir(exist_ok=True,parents=True)
    suffix='' if step==5 and not full else f'_{step}'+('_full' if full else '')
    out=TEMP/f'{key}_{start}{suffix}.jpg'
    assert cv.imwrite(str(out),grid,[cv.IMWRITE_JPEG_QUALITY,96])
    print(out.name,flush=True)
if __name__=='__main__':
    cv.setNumThreads(1)
    if len(sys.argv)>1:
        key,start,step=sys.argv[1:4]
        sheet(key,float(start),int(step),full='full' in sys.argv)
    else:
        for key in SOURCES:
            for t in STARTS:sheet(key,t)
