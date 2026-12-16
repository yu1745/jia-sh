from pathlib import Path
p=Path('outputs/sixh/fit.py')
s=p.read_text()
s=s.replace(" ema=copy.deepcopy(m).requires_grad_(False)", " ema=copy.deepcopy(m).requires_grad_(False).eval()")
s=s.replace('  if reader.view:',"""  if cfg.consistency:
   # EMA teacher sees the opposite horizontal flip with the original colors.
   with torch.no_grad():
    other=torch.where(flip,buf,buf.flip(3))
    if cfg.reverse:
     other=torch.where(rev,other.reshape(8,25,192,112,4,3).flip((1,4)).reshape_as(other),other)
    ta,tb,th=ema(other.float()/127.5-1)
    tj,tc=unpack(ta,tb,teacher)
    tj=tj.index_select(2,swapidx)*sign
    tc=tc*sign
    th=th.index_select(1,swapidx).reshape(-1,17,24,14).flip(3).flatten(2)
   objective=objective+cfg.consistency*(2.5*(pose-tj).abs().mean()+1.3*(tr-tc).abs().mean()+.035*F.kl_div(hm.log_softmax(-1),th.softmax(-1),reduction='none').sum(-1).mean())
  if reader.view:""")
s=s.replace('soft=0,project=', 'soft=0,consistency=0.,project=')
s=s.replace('    score=metrics', '    ema.eval()\n    score=metrics')
p.write_text(s)
