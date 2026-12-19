from occlusion_data import dest,views,Renderer,cv2,np
def preview():
 ren=Renderer(indoor=True)
 rows=[]
 try:
  for i,j in [(3,0),(3,1),(3,5),(1,5),(1,1),(0,5),(19,2),(4,5)]:
   images,meta=views(ren,i)
   t=40*j+30
   row=np.hstack([cv2.resize(im[t],(135,232),interpolation=cv2.INTER_AREA) for im in images])
   rows.append(row[:,:,::-1])
 finally:ren.close()
 cv2.imwrite(str(dest/'pairs.jpg'),np.hstack([np.vstack(rows[:4]),np.vstack(rows[4:])]))
if __name__=='__main__':preview()
