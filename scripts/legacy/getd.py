import pathlib,requests,hashlib
for f,h in [('config.json','1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d'),('model.safetensors','ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1')]:
 r=requests.get('https://www.modelscope.cn/models/facebook/dinov2-small/resolve/master/'+f,timeout=120)
 print(r.status_code,len(r.content),flush=True)
 assert hashlib.sha256(r.content).hexdigest()==h
 pathlib.Path('work/dino/'+f).write_bytes(r.content)
from transformers import Dinov2Model
print(Dinov2Model.from_pretrained('work/dino').config.hidden_size)
