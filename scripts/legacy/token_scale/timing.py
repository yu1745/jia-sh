from pathlib import Path
src=Path('outputs/token_scale/train.py').resolve()
s=src.read_text(encoding="utf-8-sig").replace('Path(__file__).resolve()',repr(str(src)))
s=s.replace(repr(str(src))+'.parent','Path('+repr(str(src))+').parent')
s=s.replace('(512,8,8) if large else (192,4,6)','dims')
s=s[:s.index('    best=float')] + '''
    for i in range(12,40):
        stage(i);g.replay()
    torch.cuda.synchronize()
    start=time.perf_counter()
    for i in range(40,240):
        stage(i);g.replay()
    torch.cuda.synchronize()
    print("benchmark",params,round((time.perf_counter()-start)*5,3),"ms/step",round(torch.cuda.max_memory_reserved()/2**30,2),"GiB",loss.item(),flush=True)
torch.set_num_threads(4)
with torch.cuda.stream(torch.cuda.Stream()):
    teacher=load('joint','cuda').requires_grad_(False)
    data=dataset(teacher)
    for dims in [(512,8,8),(576,12,9),(768,14,12)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        fit("large",data,teacher)
'''
exec(s)
