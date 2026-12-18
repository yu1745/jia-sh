from remix import *
ren=Renderer(indoor=True);pics=[]
for i in [838,2986,3609,1508,1746,2364]:
 c,b,y,m=fetch(i);a=motion(c);j=positions(c,b)[0];f=int(abs(y).argmax())
 x=ren.render(c,data=a);z=ren.render(c,data=b)
 hip=j[f,11:13].mean(0)
 h=c['theta'];d=c['distance']-hip[0]*np.sin(h)-hip[2]*np.cos(h)
 s=192/np.tan(np.radians(c['fov'])/2)/d
 u=int(np.clip(112+s*(hip[0]*np.cos(h)-hip[2]*np.sin(h)),72,152))
 v=int(np.clip(192-s*(hip[1]-c['height']),80,304))
 pic=np.hstack([p[v-80:v+80,u-72:u+72] for p in (x[f],z[f],z[max(0,f-7)],z[min(f+7,239)])])
 cv.putText(pic,f'{i} {y[f]:+.2f}',(2,16),0,.45,(250,50,5),1);pics.append(pic)
cv.imwrite(str(path/'detail.jpg'),np.vstack(pics)[:,:,::-1])
