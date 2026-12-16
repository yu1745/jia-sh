"""Fit independent heads on frozen student features, using only training labels."""
from student import *
import readout,decode_student

@torch.inference_mode()
def extract(folder,size):
    net=make(size,folder/'final.pt').cuda().eval()
    z=[]
    for i in range(0,L,96):
        x=load(np.arange(i,min(L,i+96)))
        for b in x.split(4):
            q=net(b.cuda(),standardized=True).cpu().reshape(len(b),60,4,32).mean(2)
            z.append(q)
    return torch.cat(z)

if __name__=='__main__':
    torch.set_num_threads(2)
    index=int(sys.argv[1]);size=sys.argv[2]
    folder=SAVE/(stages()[index]['name']+'_'+size)
    x=extract(folder,size).clone()
    print('Frozen codes',x.shape,float(x.std()),flush=True)
    torch.cuda.empty_cache()
    readout.main(x,folder)
    decode_student.run(index,size,True)
