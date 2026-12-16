"""Shared decoder for held-out and real clips. No access to pose models."""
from semantic_net import *
def actions(x):
    limits=x.new_tensor([-1 if ' / ' in rule['label'] else 0 for rule in cfg['rules'].values()])
    return torch.cat([torch.maximum(x[...,:13].clamp(max=1),limits),x[...,13:]],-1)

def axes(a):
    deg=np.rad2deg(np.unwrap(np.arctan2(a[...,5],a[...,6]),axis=-1))
    return np.concatenate([a[...,:5]*np.array(scale),deg[...,None]],-1)

videos=[
('first',HERE.parent/'BV1FyHX6zEUN_0330-0500.mp4',2700,''),
('second',HERE.parent/'BV1FyHX6zEUN_0735-0900.mp4',2550,''),
('wide',W/'dino_new30.mp4',3727,'crop=594:864:471:0,pad=594:1056:0:96:color=0x808080,'),
('occlusion',HERE.parent/'BV1rRhGekE4N.mp4',8880,'crop=360:480:246:0,pad=360:640:0:0:color=0x808080,')]
