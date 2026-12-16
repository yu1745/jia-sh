from fixed_fov import *
import statistics
def main():
    raw=[cv2.imread(str(W/'test15'/f'1500_0_{i}.jpg')) for i in range(1500,1564)]
    pairs=[(im,bounds[i%5]) for i,im in enumerate(raw)]
    rows=[]
    for workers in (1,3,6,6,3,1):
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(job,pairs[:6]))
            start=time.perf_counter();items=list(pool.map(job,pairs))
            rows.append(['det_pose',workers,len(items),64/(time.perf_counter()-start)])
    rgb=np.stack([x[-1] for x in items])
    for batch in (1,8,16,32,32,16,8,1):
        encode(rgb[:batch]);t=time.perf_counter()
        for i in range(0,64,batch):encode(rgb[i:i+batch])
        rows.append(['dino',batch,64,64/(time.perf_counter()-t)])
    with open(HERE/'extract_bench.csv','w',newline='') as h:
        wr=csv.writer(h);wr.writerow(['stage','workers_or_batch','frames','fps']);wr.writerows(rows)
    print(rows,flush=True)
    with ThreadPoolExecutor(6) as pool:build(3960,0,pool)
    m=__import__('visual_depth').VisualDepth()
    m.load_state_dict(torch.load(W/'fov_1200.pt',map_location='cpu',weights_only=True));m.eval()
    test=[]
    for b in bounds:
        path=folder/f'3960_0_{b}.npz'
        row=evaluate(path);d=np.load(path)
        v=d['v'];scores=d['scores'];z=d['z'];box=d['box']
        assert np.all(scores>0)
        x,_,_=correct(z,box,-depth(z,box,v,model=m),scores)
        t=-d['xyz'][:,2]
        np.save(path.with_suffix('.adapted.npy'),x)
        test.append([b,row[12],abs(x-t).mean(),np.ptp(t),np.ptp(x)])
    np.savetxt(HERE/'fov_confirm.csv',test,delimiter=',',header='bottom,old,new,true_span,new_span',comments='')
    print(test)
if __name__=='__main__':main()
