import train_stride as s
import torch
s.A=s.C/'smoke';s.A.mkdir(exist_ok=True)
with torch.cuda.stream(torch.cuda.Stream()):
 a=s.arrays(range(8),1,True)
 data=s.load('dev')
 y=data[1][:8*60].view(8,240,12);t=data[0][:8*60].view(8,60,32)
 for mode in ('mean','space_time','time_z','mean_z'):
  print(s.fit(1,mode,a,y,t,(a,y,t),100))
  torch.cuda.empty_cache()
