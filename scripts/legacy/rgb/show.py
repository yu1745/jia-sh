import cv2,numpy as np,json
for mode in ['portrait','wide']:
 h,w=(256,144) if mode=='portrait' else (144,256)
 ids=json.load(open('outputs/rgb/'+mode+'.json'))
 imgs=[]
 for c in ids[16:32] if mode=='portrait' else ids[:8]:
    im=cv2.imread('work/rgb/'+mode+str(c['seed'])+'.png')
    imgs.append(im[:h,:w])
 n=len(imgs)//2
 cv2.imwrite('work/rgb/'+mode+'.jpg',np.vstack([np.hstack(imgs[:n]),np.hstack(imgs[n:])]))
