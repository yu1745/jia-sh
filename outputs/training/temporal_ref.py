"""Offline local depth anchors. Input is a 30 Hz single-person track, never labels."""
import numpy as np
from detector_tcn import ray

def correct(z,box,forward,scores):
    p=ray(z[:,:,:2],box)
    hip=p[:,11:13].mean(1)
    shoulder=p[:,5:7].mean(1)
    legs=hip[:,1]-p[:,15:17,1].min(1)
    trunk=np.linalg.norm(shoulder-hip,axis=1)
    def ramp(x,a,b):return np.clip((x-a)/(b-a),0,1)
    # Reject collapsed legs and strongly foreshortened torsos.
    extent=ramp(legs/np.maximum(trunk,.01),.65,1.35)
    extent*=ramp(trunk/np.maximum(np.median(trunk),.01),.5,.85)
    conf=z[:,[5,6,11,12,13,14,15,16],2].mean(1)
    quality=extent*ramp(conf,.48,.83)*ramp(np.asarray(scores),.3,.75)
    quality*=ramp(z[:,15:17,2].mean(1),.38,.73)
    # Require support from neighbouring detections to suppress isolated spikes.
    quality=np.convolve(np.pad(quality,3,mode='edge'),np.ones(7)/7,'valid')
    uncertainty=1-ramp(quality,.18,.55)
    kernel=np.hanning(17);kernel/=kernel.sum()
    blend_curve=np.convolve(np.pad(uncertainty,8,mode='edge'),kernel,'valid')
    y=np.asarray(forward,dtype=float)
    t=np.arange(len(y))
    # Pick one reliable frame per quarter second, favouring the middle.
    anchors=[]
    for j in range(0,len(y),8):
        ix=t[j:j+8]
        k=ix[np.argmax(quality[ix]-.025*abs(ix-ix.mean()))]
        if quality[k]>=.65:anchors.append(k)
    a=np.asarray(anchors,dtype=int)
    if len(a)<3:return y-y[0],quality,a
    # Weighted local fit around reliable timestamps. Do not extrapolate a fast
    # trajectory into an unsupported prefix. Reject distant gaps by falling back.
    out=y.copy()
    for i in t:
        j=np.searchsorted(a,i)
        near=a[max(0,j-5):j+5]
        delta=near-i
        if min(abs(delta))>45:continue
        w=quality[near]**2*np.exp(-.5*((near-np.clip(i,a[0],a[-1]))/11.)**2)
        w/=max(w.sum(),1e-12)
        center=w@y[near]
        dx=delta-w@delta
        slope=(w*dx)@(y[near]-center)/(w@(dx*dx)+24)
        estimate=center-slope*(w@delta) if a[0]<=i<=a[-1] else center
        blend=blend_curve[i]*ramp(45-min(abs(delta)),0,15)
        out[i]+=blend*(estimate-y[i])
    return out-out[0],quality,a
