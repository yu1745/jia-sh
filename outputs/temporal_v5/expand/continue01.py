from student import *
torch.set_num_threads(4)
stage=stages()[-1]
source=SAVE/'w11147_M'/'final.pt'
out=SAVE/'w11147_M_continue01'
out.mkdir(exist_ok=False)
print(source,out,flush=True)
with torch.cuda.stream(torch.cuda.Stream()):
    x=load(np.r_[0:D,L:n])
    ds=Set(stage['count'],x)
    train_phase('M','pure',True,x,folder=out,logs=out,continuous=ds,factory=lambda resume: make('M',source))
    torch.cuda.synchronize()
    del x,ds
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(stage,'M',out)
