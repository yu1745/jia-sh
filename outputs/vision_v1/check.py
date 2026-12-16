import train as t
from train import *
from sequence import ros
import shutil
@torch.no_grad()
def main():
    torch.set_num_threads(3)
    t.codec=load('joint',dev).requires_grad_(False)
    t.head=load_net('gap_transformer').requires_grad_(False)
    with open(H/'held.csv','w',newline='') as h:
        w=csv.writer(h);w.writerow((H/'metrics.csv').read_text().splitlines()[0].split(','))
        for style in range(3):
            d=dataset([(12,i,min(style,1),style) for i in range(8)])
            shutil.copyfile(W/('held' if style==2 else 'vis1')/f'12_0_{min(style,1)}.jpg',H/f'style{style}.jpg')
            for name in ['pose','fusion','augmented']:
                m=build()
                m.load_state_dict(torch.load(H/f'{name}.pt',map_location=dev,weights_only=True))
                row=score(m,d,name!='pose')
                w.writerow([name,'12_'+str(style),*row])
                print(style,name,np.round(row,3))
            x,s,v,j,r=d
            z,p=forward(m.eval(),x,s,v)
            a=t.codec.decode(z).reshape(len(x),100,17,3)
            ix=torch.arange(100,device=dev)
            path=torch.lerp(p[:,ix//4],p[:,(ix//4+1).clamp(max=24)],(ix%4)[None,:,None]/4)
            pred=a+(path-hip(a)).unsqueeze(2)
            y=torch.cat([pred,pred[:,-1:].expand(-1,20,-1,-1)],1)
            _,u=t.head(*observe(y,0.,torch.zeros(y.shape[:2],dtype=torch.bool,device=dev)))
            R=ortho(u[:,0:100:4])
            out=[]
            for i in range(8):
                def sixaxes(q,A):
                    data=ros((q[i]-q[i,:1]).cpu().numpy(),A[i].cpu().numpy())
                    norm=data[:,:3]/np.maximum(.01,np.abs(data[:,:3]).max(0))
                    return np.c_[data,norm]
                frames=np.load(W/f'vis1/12_{i}_0.npz')['frames']
                out.append(np.c_[frames*0+i,frames,sixaxes(hip(j)[:,::4],r),sixaxes(p,R)])
            header='clip,frame,'+','.join(prefix+'_'+k for prefix in ['ref','pred'] for k in 'x_m y_m z_m roll pitch yaw nx ny nz'.split())
            np.savetxt(H/f'axes{style}.csv',np.concatenate(out),delimiter=',',header=header,comments='',fmt='%.7f')
if __name__=='__main__':main()
