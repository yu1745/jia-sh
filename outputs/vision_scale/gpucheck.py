from extract import *
c=json.loads((H/'manifest.json').read_text())[0]
chunk=json.loads((W/'probe.json').read_text())
imgs,_=composite(c,chunk)
assert np.all(np.isfinite(imgs)) and imgs.std()>10
results=[]
for s in [session(),pose_session()]:
    detect(s,imgs[0])
    now=time.perf_counter()
    results.append(np.stack([detect(s,i) for i in imgs]))
    print(s.get_providers(),len(imgs)/(time.perf_counter()-now),flush=True)
print('avg pixel diff',np.abs(results[0][:,:,:2]-results[1][:,:,:2]).mean(),flush=True)
