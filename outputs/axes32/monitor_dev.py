from rgbdata import load
from decoder import *
dev=load('dev')
for d in [H,H/'long',H/'large',H/'visual']:
 ck=torch.load(d/'decoder.pt',map_location='cpu',weights_only=True)
 m=Decoder(ck.get('width',192),ck.get('layers',4)).cuda()
 m.load_state_dict(ck['state'])
 print(d.name,ck['step'],score(m,dev))
