from pathlib import Path
p=Path('outputs/sixh/fit.py')
s=p.read_text()
s=s.replace(" aug=torch.rand(steps,8,8,1,1,1,1", " aug=torch.rand(steps,16 if cfg.color else 8,8,1,1,1,1")
s=s.replace('''   col=(jitter[3:6].flatten(1).T.contiguous().repeat(1,4).reshape(8,1,1,1,12)-.5)*.24
   inp=inp+col''','''   def rgb(v):return (v.flatten(1).T.contiguous().repeat(1,4).reshape(8,1,1,1,12)-.5)
   active=(jitter[7]<cfg.prob).float()
   gain=(rgb(jitter[3:6])*.38+(jitter[8]-.5)*.35)*active
   bias=(rgb(jitter[9:12])*.10+(jitter[12]-.5)*.20)*active
   gamma=(jitter[13]-.5)*.53*active
   inp=inp.clamp(-1.,1.)
   inp=inp+(1-inp.square())*gamma
   inp=(inp*(1+gain)+gain+bias).clamp_(-1.,1.)
   if cfg.color>=2:
    rgbview=inp.view(8,25,192,112,4,3)
    gray=rgbview.mean(-1,True)
    sat=(jitter[14]-.65)*.85*active
    inp=(rgbview+(rgbview-gray)*sat.unsqueeze(-1)).flatten(-2)''')
s=s.replace('color=0,every=1000','color=0,prob=.7,every=1000')
s=s.replace(' reader.pool.shutdown()',""" if cfg.color:
  save_path=H/(name+'_end.pt')
  atomic(save_path,dict(state=ema.state_dict(),arch=arch,step=steps,metrics=metrics,config=vars(cfg)))
 reader.pool.shutdown()""")
p.write_text(s)
