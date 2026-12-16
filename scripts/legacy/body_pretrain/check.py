import json,numpy as np,cv2
jobs=json.load(open('outputs/portrait_gpu/jobs.json'))
alpha=np.load('work/body_pretrain/alpha.npy')
x=[np.load(f'work/pretrain/v{b}.npy',mmap_mode='r') for b in (0,1)]
out=[]
for i in [51,100,147,190]:
 row=[]
 for b in (0,1):
    im=x[b][i,9,:,:,:3][:,:,::-1]
    w=cv2.resize(alpha[b,i,9],(112,192))
    row.extend([im,((1-w[:,:,None])*.16*im+w[:,:,None]*im).astype('uint8')])
 out.append(np.hstack(row))
cv2.imwrite('work/body_pretrain/check.jpg',np.vstack(out))
print(np.mean(alpha[:,48:])*12/(1+np.mean(alpha[:,48:])*11))
