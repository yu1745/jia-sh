from rear_plan import B,L,np,json
from hard_render import start,render
import base64
original=render.payload
def payload(i,c):
    if not c.get('tail'):return original(i,c)
    suffix=f"_{c['start']}" if c['kind']=='brief' else ''
    a=np.fromfile(B/f"tails/{c['id']}{suffix}.raw",'f').reshape(100,87)
    for k in (10,53,80):a[:,k:k+3]-=np.array(c['delta'])/.105
    bg=(render.W/f"rgb/portrait{c['bgseed']}_bg.png").read_bytes()
    return json.dumps([i,c,base64.b64encode(bg).decode(),base64.b64encode(a).decode()]).encode()
if __name__=='__main__':
    render.stream.payload=payload
    start(B,L)
