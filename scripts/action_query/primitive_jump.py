"""Paired jump phrases at 30 Hz. Distances are in metres, root relative to rest.

The root is ballistic between push-off and touchdown. Ankles follow the
same parabola with an extra knee tuck, and stay planted throughout stance.
The boolean return marks only the strictly airborne frames, not touchdown.
"""
import numpy as np
from primitive_steps import _quat

OPS = ('hop', 'jumping_jack', 'lateral_jump', 'forward_jump')
FPS = 30
G = 9.81
SCALE = np.array([.105, .105, -.105])

def _smooth(p):
    p = np.clip(p, 0., 1.)
    return p*p*(3.-2.*p)

def apply(z, rig, op, strength, direction, seed, *, stance=-.074):
    """Write the two-foot controls and root, leaving all other channels alone."""
    n = len(z)
    if z.shape != (n, 87) or z.dtype.kind != 'f' or n < 90:
        raise ValueError('Expected float [n,87], n >= 90')
    if op not in OPS or not (.35 <= strength <= 1.) or direction not in (-1, 1):
        raise ValueError((op, strength, direction))
    r = np.random.default_rng(seed)
    lengths = []
    for side in ('L', 'R'):
        hip,knee,ankle = (rig.orig[side+k] for k in ('Thigh','Calf','Foot'))
        lengths.append(np.linalg.norm(hip-knee) + np.linalg.norm(knee-ankle))
    scale = np.clip(min(lengths)/.88, .81, 1.10)
    # Keep phrases short on long tracks, close the stance after each pair.
    pairs = max(1, int(n // 98))
    bounds = np.linspace(0, n, pairs*2+1, dtype=int)
    air = np.zeros(n, bool)
    for pair in range(pairs):
        amplitude = scale * strength
        travel = np.zeros(3)
        if op == 'lateral_jump':
            travel[0] = direction * amplitude * r.uniform(.178, .239)
        if op == 'forward_jump':
            travel[2] = direction * amplitude * r.uniform(.158, .211)
        apart = amplitude * r.uniform(.100, .145) if op == 'jumping_jack' else 0.
        for leg in range(2):
            i, j = bounds[2*pair+leg:2*pair+leg+2]
            count = j-i
            flight = int(round(5.5 + 5.3*strength + r.uniform(-.45, .45)))
            if op == 'hop':flight -= 1
            duration = flight/FPS
            launch = int((count-1-flight)*.5)
            t = (np.arange(count)-launch)/FPS
            mask = (t > 0) & (t < duration)
            air[i:j] = mask
            # Smooth deceleration into the squat. The last 5 frames use
            # constant acceleration, exactly matching the ballistic velocity.
            push = 5/FPS
            neutral = stance
            # The wide landing of a jack needs bent knees even at rest.
            # Lower only the wide stance. The ballistic segment is unchanged.
            if apart and stance > -.05:
                wide = (t >= duration) if leg == 0 else (t < 0)
                neutral = np.where(wide, stance-.22*apart, stance)
            extend = -.047 if apart > 0 else -.035
            v = .5*G*duration
            low = extend - .5*v*push
            edge = np.minimum(t, duration-t)
            ease = _smooth((edge+push+9/FPS)/(9/FPS))
            y = neutral + (low-neutral)*ease
            y = np.where(edge > -push, low + .5*v/push*(edge+push)**2, y)
            height = .5*G*np.maximum(t*(duration-t), 0.)
            y = np.where(mask, extend+height, y)
            # Horizontal acceleration before takeoff, constant speed in
            # flight, then symmetrical braking while the feet are planted.
            travel_time = duration+push
            u = np.where(t < 0, np.maximum(t+push,0.)**2/(2*push),
                         np.where(t <= duration, .5*push+t,
                                  travel_time-np.maximum(duration+push-t,0.)**2/(2*push)))
            u /= travel_time
            progress = np.clip(t/duration, 0., 1.)
            contact = _smooth(progress)
            if leg == 1:u,contact = 1-u,1-contact
            root = u[:,None]*travel
            root[:,1] = y
            z[i:j,10:13] = root/SCALE
            tuck = r.uniform(.018, .046)*amplitude*np.sin(np.pi*progress)**2
            for sign,col in ((1,53),(-1,80)):
                offset = contact[:,None]*travel
                offset[:,0] += sign*(.042 + apart*contact)
                offset[:,1] = np.where(mask, height+tuck, 0.)
                offset[:,2] -= .5*tuck
                z[i:j,col:col+3] = offset/SCALE
                q = _quat(sign*(12.+48.*apart*contact))
                z[i:j,col-4:col] = q
                z[i:j,col+3:col+7] = q
    return air

def audit():
    import json,subprocess
    from roll8_data import g,Renderer,cv2
    from four_data import recipes
    import primitive_steps as steps
    import primitive_arms as arms
    folder=g.out.parent/'primitives_v2'/'jump'
    folder.mkdir(exist_ok=True,parents=True)
    r=np.random.default_rng(94589)
    ren=Renderer(indoor=True)
    gallery=[];checks=[];shoes=[]
    try:
        for j in range(320):
            rig,_=ren.load(('01','02','03','04','05','07','08','09')[j%8])
            n=90 if j<8 else int(r.integers(90,488))
            z=np.zeros((n,87),'f')
            op=OPS[j%len(OPS)]
            a=apply(z,rig,op,r.uniform(.35,1.),r.choice([-1,1]),j)
            stand=np.zeros_like(z)
            steps.apply(stand,rig,[dict(op='stand',start=0,end=n,cycles=1,
                                       seed=0,strength=1.,direction=1)])
            np.testing.assert_allclose(z[[0,-1]],stand[[0,-1]],atol=1e-6)
            assert np.isfinite(z).all() and np.array_equal(a,z[:,54]>0) and np.array_equal(a,z[:,81]>0)
            root=z[:,10:13].astype(float)*SCALE
            acc=np.diff(root,n=2,axis=0)*FPS**2
            error=np.max(np.abs(acc[a[1:-1]]+[0,G,0]))
            assert error < .001
            for col in (53,80):
                foot=z[:,col:col+3]*SCALE
                assert np.abs(np.diff(foot,axis=0)[~(a[1:]|a[:-1])]).max()<1.e-6
            checks.append([n,a.sum(),error,root[:,1].max(),root[:,1].min()])
        cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s','224x384','-r','30','-i','-','-an','-vcodec','libx264','-preset',
             'veryfast','-crf','16','-threads','2','-pix_fmt','yuv420p',str(folder/'jumps.mp4')]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as video:
            for j in range(12):
                op=OPS[j%4]
                body=('01','03','05','07','08','09','02','04')[j%8]
                rig,_=ren.load(body)
                z=np.tile(g.motion(dict(y=[0]*5,period=[16]*5,phase=[0]*5))[0],(240,1))
                intensity=(1.,.61,.35)[j//4]
                a=apply(z,rig,op,intensity,1 if j<4 else -1,87+j)
                # Demonstration-only arm and spine layers. apply itself never
                # modifies the upper body, allowing independent choreography.
                pitch=np.deg2rad(108*np.maximum(0,-.074-.105*z[:,11]))
                z[:,17]=-np.sin(pitch*.5);z[:,20]=np.cos(pitch*.5)
                for side in 'LR':
                    if op=='jumping_jack':
                        events=[dict(op='overhead' if i%2 else 'rest',start=max(0,60*i-30),end=min(240,60*i+30),
                                     cycles=1,direction=1,strength=.92,seed=85+j+i) for i in range(5)]
                    else:
                        events=[dict(op='swing',start=0,end=240,cycles=4,direction=-1,strength=.53,seed=85+j)]
                    arms.apply(z,rig,side,events)
                cfg=dict(recipes[1238],aim=1.,height=1.,seed=7324+j,offset=0.,
                         distance=3.93 if op=='jumping_jack' else 3.63,wear=body,theta=(.15,.42,.12,1.32,-1.2,3.14,-.27,-1.4)[j%8],
                         fov=41.,tint=16777215,black=False,pants=0.,sleeve=0.)
                rgb=ren.render(cfg,data=z)
                gap=ren.indoor.contact['after']
                assert np.abs(gap[~a]).max()<1e-5
                shoes.append(dict(op=op,body=body,intensity=intensity,expected=int(a.sum()),visible=int((gap>.005).sum()),
                                  peak_gap_m=float(gap.max()),peak_target_m=float(.105*z[:,54].max())))
                video.stdin.write(rgb[:120].tobytes())
                row=[]
                for t in (0,20,25,30,35,41,60,90):
                    im=cv2.resize(rgb[t],(122,208))[:,:,::-1].copy()
                    cv2.putText(im,f'{j}.{t} {gap[t]*100:.1f}',(3,14),0,.41,(20,245,245),1,cv2.LINE_AA)
                    row.append(im)
                gallery.append(np.hstack(row))
            video.stdin.close();assert video.wait()==0
        cv2.imwrite(str(folder/'samples.jpg'),np.vstack(gallery))
        c=np.array(checks)
        details=dict(cases=len(checks),frames=int(c[:,0].sum()),airborne=int(c[:,1].sum()),
                     max_gravity_error=float(c[:,2].max()),root_y_range=[float(c[:,4].min()),float(c[:,3].max())],
                     native=shoes)
        (folder/'stats.json').write_text(json.dumps(details,indent=2))
        print(details)
    finally:ren.close()

if __name__=='__main__':audit()
