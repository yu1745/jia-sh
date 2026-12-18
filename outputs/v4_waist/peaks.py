from fix_ik import *
pics=[]
for i,c in enumerate(json.loads((H/'kpop_plan.json').read_text())):
 j,_,_=positions(c,fixed(c));t=audit(j).argmax()
 pic=cv.resize(np.load(P/f'fixed{i}.npy','r')[t],(112,192))
 cv.putText(pic,str(i),(4,20),0,.55,(255,0,0),2)
 pics.append(pic)
cv.imwrite(str(H/'peaks.jpg'),np.vstack([np.hstack(pics[n:n+9]) for n in (0,9,18)])[:,:,::-1])
