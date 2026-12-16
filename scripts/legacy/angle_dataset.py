import sys,json,base64,subprocess,time
sys.path.insert(0,'../outputs/training')
from rtmpose import detect,session,cv2,np
ss=session()
proc=subprocess.Popen(['node','angles.cjs'],stdout=subprocess.PIPE)
rows={'1':[],'3':[]}
start=time.time()
for line in proc.stdout:
    k,chunk=json.loads(line)
    for f,gt,img in chunk:
        frame=cv2.imdecode(np.frombuffer(base64.b64decode(img),np.uint8),1)
        rows[k].append((f,gt,detect(ss,frame)))
    if len(rows[k])%500==0:print(k,len(rows[k]),round(time.time()-start),flush=True)
    if len(chunk)<50:
        f,gt,z=map(np.array,zip(*rows[k]))
        np.savez('angle_rtm_'+k+'.npz',frames=f,xy=gt,z=z)
assert proc.wait()==0
print([len(x) for x in rows.values()])
