"""Check rendered transition windows from the synthetic VMD, separate from training."""
from stream import H,W,render,np,json,cv2
a=np.fromfile(W/'recombine/demo.bin','f').reshape(-1,17,3)
configs=json.loads((W/'scale10k/s000.json').read_text())['jobs']
jobs=[]
labels=[]
for n,t in enumerate(range(97,len(a)-50,90)):
    c=configs[n].copy()
    i=t-50
    j=a[i:i+100].copy()
    delta=j[:,11:13].mean((0,1));delta[1]=0
    j-=delta
    d,h=4.,1.
    x,y,z=(j-[0,h,-d]).transpose(2,0,1)
    offset=float((x.min()+x.max())/2)
    span=max(2.15,2.1*d*((abs(x-offset)+.17)/z).max()*16/9,2.1*d*((abs(y)+.17)/z).max())
    c.update(id='demo',start=i,delta=delta.tolist(),offset=offset,fov=float(np.rad2deg(2*np.arctan(span/(2*d)))),span=float(span),theta=0,distance=d,height=h,aim=h)
    jobs.append(c)
    labels.append(np.stack([56+(x-offset)*d/z/span*192,96-y*d/z/span*192],-1))
frames=[None]*len(jobs)
def save(i,v):
    assert v is not None
    x=v.reshape(25,192,112,4,3).transpose(0,3,1,2,4).reshape(100,192,112,3)
    tiles=[]
    for f in [39,45,50,55,61]:
        im=x[f,:,:,::-1].copy()
        for p in labels[i][f]:cv2.circle(im,tuple(p.astype(int)),1,(35,225,230),-1)
        tiles.append(im)
    frames[i]=np.hstack(tiles)
print(render(jobs,save,1))
cv2.imwrite(str(H/'joins.jpg'),np.vstack(frames))
