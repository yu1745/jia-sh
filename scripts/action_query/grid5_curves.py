"""Paired counterfactuals applied before foot IK, transfer and surface checks."""
import numpy as np
FAMILIES=('isolate','drive','circle','combo','bow','low','drive','circle')

def apply_study(q,s,t):
    r=np.random.default_rng(s['seed'])
    family=s['kind']
    a=np.minimum(t,8-t).clip(0,.82)/.82
    edge=a*a*(3-2*a)
    phase=2*np.pi*t/r.choice([3.,4.,5.,6.,8.])+r.uniform(-np.pi,np.pi)
    wave=s['sign']*edge*np.sin(phase)
    gain=r.uniform(12.,23.)
    q['pelvis_pitch']=gain*wave
    # Positive pelvis pitch tips the forward axis down. Thrust is negative.
    q['surge']=-r.uniform(.055,.105)*wave
    q['pitch']*=.24
    q['chest_pitch']*=.3
    q['descent']=np.minimum(.18,q['descent']+.04*edge)
    q['twist']*=.6
    if family=='isolate':
        q['surge']*=0.
        for k in ('pitch','chest_pitch','lean','roll','twist','chest','shift'):q[k]*=0.
    if family=='drive':
        q['pitch']+=r.uniform(4.,12.)*wave
        q['roll']*=.25
        q['lean']*=.4
    if family=='circle':
        side=edge*np.cos(phase)
        q['roll']=r.uniform(12.,20.)*side
        q['shift']=.071*side
        q['lean']=-5*side
        q['pitch']+=6*wave
    if family=='combo':
        q['pitch']+=8*wave
        q['surge']*=.4
    if family=='bow':
        # No movement of the pelvic pitch angle, even during a pronounced bend.
        q['pelvis_pitch']*=0.
        q['pitch']=edge*13+23*wave
        q['surge']*=0.
        q['roll']*=.35
    if family=='low':
        q['descent']=edge*(.245+.101*np.cos(phase))
        q['pitch']=12*edge+5*wave
        q['roll']*=.64
        q['surge']*=.55
