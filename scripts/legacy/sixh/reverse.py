from pathlib import Path
p=Path('outputs/sixh/fit.py')
s=p.read_text()
s=s.replace('  a,b,hm=m(inp)','''  if cfg.reverse:
   rev=jitter[6]<cfg.reverse
   backward=inp.reshape(8,25,192,112,4,3).flip((1,4)).reshape_as(inp)
   inp=torch.where(rev,backward,inp)
   jj=torch.where(rev.squeeze(-1),jj.flip(1),jj)
   cc=torch.where(rev.reshape(8,1,1),cc.flip(1)-cc[:,-1:],cc)
   uu=torch.where(rev.squeeze(-1),uu.flip(1),uu)
  a,b,hm=m(inp)''')
s=s.replace('flip=.5,color=0','flip=.5,reverse=0.,color=0')
p.write_text(s)
