from pathlib import Path
import numpy as np, torch
p=Path('outputs/v4_waist')
old=torch.load(p.parent/'jepa/hi/best.pt',map_location='cpu',weights_only=True)['tail']
for k in ('vit2','vit4'):
 if not (p/'dual'/f'{k}.pt').exists():continue
 t=torch.load(p/'dual'/f'{k}.pt',map_location='cpu',weights_only=True)['tail']
 print(k,len(t),sum(x.numel() for x in t.values()),sum(float((old[n]-v).square().sum()) for n,v in t.items())**.5/sum(float(old[n].square().sum()) for n in t)**.5)
