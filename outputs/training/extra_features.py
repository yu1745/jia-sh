from pathlib import Path
import cv2,numpy as np,json,torch,time
from torch.nn import functional as F
from safetensors.torch import load_file
root=Path(__file__).resolve().parents[2]/'work'
dev='cuda'
weights=load_file(str(root/'dino/model.safetensors'),device='cuda:0')
@torch.inference_mode()
def encode(im):
    x=torch.tensor(im,device=dev).permute(0,3,1,2).float()/255
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    w=weights
    def linear(x,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
    def norm(x,k):return F.layer_norm(x,(384,),w[k+'.weight'],w[k+'.bias'],1e-6)
    k='embeddings.patch_embeddings.projection'
    x=F.conv2d(x,w[k+'.weight'],w[k+'.bias'],stride=14).flatten(2).transpose(1,2)
    b=len(x)
    p=w['embeddings.position_embeddings']
    grid=F.interpolate(p[:,1:].transpose(1,2).reshape(1,384,37,37),size=(16,16),mode='bicubic',align_corners=False)
    x=torch.cat([w['embeddings.cls_token'].expand(b,-1,-1)+p[:,:1],x+grid.flatten(2).transpose(1,2)],1)
    for i in range(12):
        k=f'encoder.layer.{i}.'
        z=norm(x,k+'norm1')
        qkv=[linear(z,k+'attention.attention.'+m).view(b,257,6,64).transpose(1,2) for m in ['query','key','value']]
        z=F.scaled_dot_product_attention(*qkv).transpose(1,2).reshape(b,257,384)
        x=x+linear(z,k+'attention.output.dense')*w[k+'layer_scale1.lambda1']
        x=x+linear(F.gelu(linear(norm(x,k+'norm2'),k+'mlp.fc1')),k+'mlp.fc2')*w[k+'layer_scale2.lambda1']
    return F.avg_pool2d(norm(x,'layernorm')[:,1:].transpose(1,2).reshape(b,384,16,16),4).flatten(2).transpose(1,2).half().cpu().numpy()
t=time.perf_counter()
for id in ['420','3330','6780']:
    a=np.array(json.loads((root/f'extra_rgb/{id}.json').read_text()))
    rgb=np.stack([cv2.imread(str(root/f'extra_rgb/12_{int(f)}.jpg'))[:,:,::-1] for f in a[:,0]])
    features=np.concatenate([encode(rgb[j:j+8]) for j in range(0,len(a),8)])
    assert np.isfinite(features).all()
    np.savez(root/f'new_{id}_cache.npz',features=features,xy=a[:,1:],frames=a[:,0].astype(int))
    print(id,features.shape,time.perf_counter()-t)
