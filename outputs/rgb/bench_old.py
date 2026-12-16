"""Time the previous cached-feature training step on the same GPU. No feature extraction."""
import sys,torch,time,inspect
from pathlib import Path
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'vision_scale'))
import scaling as s
code=inspect.getsource(s.run)
code=code[:code.index('    for i in range(11')].replace('(16,),device=dev','(8,),device=dev')+"""
    for _ in range(60):g.replay()
    torch.cuda.synchronize()
    start=time.perf_counter()
    for _ in range(1000):g.replay()
    torch.cuda.synchronize()
    print('ms/step',time.perf_counter()-start,'MB',torch.cuda.max_memory_allocated()/1e6)
"""
exec(code,s.__dict__)
torch.set_num_threads(3)
with torch.cuda.stream(torch.cuda.Stream()):
    s.t.codec=s.t.load('joint','cuda').requires_grad_(False)
    ds=s.data([c for c in s.jobs if c['tier']>=0])
    s.run(ds,551,7200)
