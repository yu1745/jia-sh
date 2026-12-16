"""Export short side-by-side previews for local inspection, no feature extraction."""
import json,subprocess
import cv2
import numpy as np
from bench import recipes,HERE
from native_gl import Renderer
from rooms import STYLES

DEST=HERE/'preview'
IMG=DEST/'assets/images'
VIDEO=DEST/'assets/videos'
ROWS=(0,1433,102,1389)

def movie(path,left,right):
    args=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
          '-s','432x384','-r','30','-i','-','-an','-vcodec','libx264','-preset','veryfast',
          '-threads','4','-g','30','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as p:
        for i in range(0,len(left),15):
            both=np.concatenate((left[i:i+15,:,4:-4],right[i:i+15,:,4:-4]),axis=2)
            p.stdin.write(both.tobytes())
        p.stdin.close()
        if p.wait():raise RuntimeError('Preview export failed')

def save(path,rgb):
    if not cv2.imwrite(str(path),rgb[:,:,::-1]):raise IOError(path)

def main():
    for d in (IMG,VIDEO):d.mkdir(parents=True,exist_ok=True)
    old=Renderer(indoor=False)
    try:reference={i:old.render(recipes[i]) for i in ROWS}
    finally:old.close()
    new=Renderer()
    try:
        # Keep a fixed camera, avatar, motion and timestamp while switching rooms.
        notes={}
        for i in ROWS:
            for style in STYLES:
                path=f'{i}-{style}'
                frames=new.render(dict(recipes[i],room=style))
                track=new.indoor.contact
                save(IMG/(path+'.jpg'),frames[110,:,4:-4])
                movie(VIDEO/(path+'.mp4'),reference[i],frames)
            notes[i]=int(track['after'].argmax()) if i==102 else int(abs(track['correction']).argmax())
            print(i,notes[i],flush=True)
        tiles=[]
        for i,style in zip([0,1196,1238,1433,186,1353,1396,188],STYLES):
            tiles.append(new.render(dict(recipes[i],room=style))[110,:,4:-4].copy())
        sheet=np.full((774,882,3),238,'u1')
        for k,tile in enumerate(tiles):
            y=(k//4)*390;x=(k%4)*222
            sheet[y:y+384,x:x+216]=tile
        save(IMG/'rooms.png',sheet)
    finally:new.close()
    html=HERE/'preview.html'
    (DEST/'index.html').write_text(html.read_text(encoding='utf8').replace('__FRAMES__',json.dumps(notes)),encoding='utf8')

if __name__=='__main__':main()
