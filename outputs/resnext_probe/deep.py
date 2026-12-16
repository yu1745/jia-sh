"""Final ResNeXt stage. Hold training features only in RAM."""
import train as t
import sys,gc
from encode import extract,torch,N,D,P,rows,np
if __name__=='__main__':
    sys.argv=['deep.py','resnext4','--deep']
    with torch.cuda.stream(torch.cuda.Stream()):
        bank=extract(memory=True)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        np.save(P/'deep_test.npy',bank[D:].numpy())
        np.save(P/'deep_rows.npy',rows[D:])
        t.bank=lambda mode,i,j:bank[i:j]
        t.main()
