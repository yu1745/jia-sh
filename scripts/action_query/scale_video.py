"""Encode current versus original GridRoll roll only. Preserve the existing review page."""
import native_review as nv
from real_clips import KEYS
from native_review import base,cv2,json,np,sys,glyph,ink,white,colors
dance='--dance' in sys.argv
adapt='--adapt' in sys.argv
out=base/'roll_scale'/('real_dance' if dance else 'real_mix' if adapt else 'real')
def values(key,n,fps):
 t=np.arange(n)/fps
 data=np.loadtxt(out/f'{key}.csv',skiprows=1,delimiter=',')
 track=np.array(json.loads((base/'natural'/f'{key}.json').read_text()))
 state=np.stack([np.interp(t*6-.5,np.arange(len(track)),track[:,j]) for j in (2,3,7)],1)
 assert abs(len(data)/30-n/fps)<.05
 return zip(state,np.interp(t,data[:,0],data[:,-2 if adapt else 1]),np.interp(t,data[:,0],data[:,-1]))

def overlay(frame,track,prev,new):
 H,W=frame.shape[:2];s=min(H/600,W/335)
 def d(x):return max(1,round(s*x))
 x,y,l=track
 half=min(l*H*.54,W*.26,H*.18)
 ox=round(np.clip(x*W,half+2,W-half-2));oy=round(np.clip(y*H,d(94),H-d(84)))
 def line(angle,a,b,color,width):
  dx,dy=half*np.array([np.cos(np.deg2rad(angle)),-np.sin(np.deg2rad(angle))])
  cv2.line(frame,(round(ox+a*dx),round(oy+a*dy)),(round(ox+b*dx),round(oy+b*dy)),color,d(width),cv2.LINE_AA)
 for c,w in ((ink,5),(white,2.4)):
  for a in np.arange(-1.,1.,.125):line(prev,a,a+.067,c,w)
 for c,w in ((ink,6),(colors[6],3.7)):line(new,-.86,.86,c,w)
 cv2.circle(frame,(ox,oy),d(2.4),ink,-1,cv2.LINE_AA)
 cy=oy-round(half*.45)-d(15);cx=round(np.clip(ox,d(98),W-d(98)))
 cv2.rectangle(frame,(cx-d(94),cy-d(12)),(cx+d(94),cy+d(12)),ink,-1)
 left,right=('原 F','舞蹈') if dance else ('续训','基元') if adapt else ('旧','十倍')
 for text,off,col in [(f'{left} {prev:+.1f}°',-46,white),(f'{right} {new:+.1f}°',42,colors[6])]:
  g=glyph(text,d(12),col);h,w=g.shape[:2]
  u=cx+round(off*s)-w//2;v=cy-h//2
  frame[v:v+h,u:u+w]=g
if __name__=='__main__':
 for key in [k for k in sys.argv[1:] if k not in ('--adapt','--dance')] or KEYS:
  nv.render(key,out=out,values=values,overlay=overlay)
