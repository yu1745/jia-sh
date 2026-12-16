from common import *
import choose as ch
sys.path.insert(0,str(H.parent/'motion'))
from evaluate import load_net
from motion import ortho
@torch.no_grad()
def main():
 torch.set_num_threads(3)
 m=restore(H/'best.pt').eval();teacher=teacher_init();head=load_net('gap_transformer')
 tests=dataset('test',4)
 for ix in [141,5,103,54]:
  shardid,localid,c=ch.rows[ix]
  x,j,ct,uv,ids=tests[shardid]
  k=ix-sum(len(y[0]) for y in tests[:shardid]);assert ids[k]==c['id']
  start=k//8*8
  a,b,_=m(x[start:start+8].cuda().float()/127.5-1)
  pose,tr=unpack(a,b,teacher)
  obs=(torch.cat([pose,pose[:,-1:].expand(-1,20,-1,-1)],1).flatten(2),F.pad(b.reshape(len(b),100,3),(0,0,0,20)),torch.zeros(len(b),120,dtype=torch.bool,device='cuda'))
  p,r=head(*obs);k1=k-start
  pred=pose[k1].cpu().numpy();gt=j[k].numpy()
  xyz=tr[k1].cpu().numpy();truth=ct[k].numpy()
  err=np.linalg.norm(gt-pred,axis=2).mean(1)*1000;depth=np.abs(xyz[:,2]-truth[:,2])*1000
  assert abs(err.mean()-ch.m[ix,1])<.15 and abs(depth.mean()-ch.m[ix,4])<.15
  pos,rot=ch.ref[ix]
  target=ch.angles(rot);rp=ortho(r[k1,:100]).cpu().numpy()
  angles=ch.angles(rp)
  angles+=360*np.round((target[0]-angles[0])/360)
  e=np.degrees(np.arccos(np.clip(((rp*rot).sum((1,2))-1)/2,-1,1)))
  def ros(v):return v[:,[2,0,1]]*[-1,1,1]
  posp=p[k1,:100].cpu().numpy()
  print(ix,err.mean(),depth.mean(),e.mean(),np.abs((target[:,2]-angles[:,2]+180)%360-180).mean(),np.ptp(pos[:,2]),np.ptp(posp[:,2]),flush=True)
  img=x[k].numpy().reshape(25,192,112,4,3).transpose(0,3,1,2,4).reshape(100,192,112,3)[:,:,2:-2]
  np.savez(P/f'clip{ix}.npz',img=img,gt=gt,pred=pred,actual=np.c_[ros(pos),target],model=np.c_[ros(posp),angles],err=err,depth=depth,rotation_error=e)
if __name__=='__main__':main()
