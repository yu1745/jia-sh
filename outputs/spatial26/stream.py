from pathlib import Path
from renderer import build,resize,H,P,W,torch,np,cv2,json,threading,uuid,os,time,subprocess,BaseHTTPRequestHandler,ThreadingHTTPServer
import base64
P=W/'fastscene';P.mkdir(exist_ok=True)
JS="""
(async()=>{
 const wait=t=>new Promise(r=>setTimeout(r,t))
 while(!window.capture||!document.querySelector('#frame').innerText)await wait(20)
 if(!/NVIDIA/.test(window.gpuName()))throw Error('Missing GPU')
 const base=location.href.split('?')[0]
 let last=Promise.resolve()
 for(;;){
   const res=await fetch(base+'/next',{cache:'no-store'})
   if(res.status===204)break
   const [id,c,bg,raw]=await res.json()
   window.rawBlock=raw;c.start=0
   window.cfg=c;window.black=c.black
   const im=new Image();im.src='data:image/png;base64,'+bg;await im.decode();window.back=im
   let out
   for(let j=0;j<100;j++)out=window.capture(String(c.seed),j,c.wear,c.theta,c.distance,c.sleeve,c.pants)
   await last
   last=fetch(base+'/'+id,{method:'POST',body:out}).then(r=>{if(!r.ok)throw Error('write failed')})
 }
 await last
})().catch(e=>fetch(location.href.split('?')[0]+'/error',{method:'POST',body:String(e)}))
"""
def payload(i,c):
    bank=W/'recombine/demo.raw' if c['id']=='demo' else W/f"scale10k/{int(c['id'])}.raw"
    with open(bank,'rb') as f:
        f.seek(c['start']*348)
        a=np.frombuffer(f.read(34800),np.float32).reshape(100,87).copy()
    for k in [10,53,80]:a[:,k:k+3]-=np.array(c['delta'])/.105
    bg=(W/f"rgb/portrait{c['bgseed']}_bg.png").read_bytes()
    return json.dumps([i,c,base64.b64encode(bg).decode(),base64.b64encode(a).decode()]).encode()
def convert(buf):
    rgba=np.frombuffer(buf,np.uint8).reshape(2560,1440,4)
    a=torch.from_numpy(rgba.copy()).cuda().flip(0)[:,:,:3].reshape(10,256,10,144,3).permute(0,2,1,3,4).reshape(100,256,144,3)
    border=torch.cat([a[:,0],a[:,-1],a[:,:,0],a[:,:,-1]],1)
    if (border.amax(0)-border.amin(0)).max().item()>6:return None
    return resize(a)
def render(jobs,store,workers=2,*,sample25=False):
    import queue
    torch.set_num_threads(2);cv2.setNumThreads(1)
    build('sample25' if sample25 else 'fast')
    script=JS.replace('j<100;j++','j<100;j+=4') if sample25 else JS
    expected=720*1280*4 if sample25 else 1440*2560*4
    page=(W/'spatial26b/page.html').read_bytes().replace(b'</html>',b'<script>'+script.encode()+b'</script></html>')
    key='/'+uuid.uuid4().hex;pending=iter(enumerate(jobs));results=queue.Queue(maxsize=workers*2)
    lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def handle(self):
            try:super().handle()
            except (ConnectionResetError,BrokenPipeError):
                if len(seen)!=len(jobs):raise
        def log_message(self,*a):pass
        def do_GET(self):
            if self.path.startswith(key+'?'):
                data=page;kind='text/html; charset=utf-8'
            elif self.path==key+'/next':
                with lock:task=next(pending,None)
                if task is None:
                    self.send_response(204);self.end_headers();return
                data=payload(*task);kind='application/json'
            else:return self.send_error(404)
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        def do_POST(self):
            if not self.path.startswith(key+'/'):return self.send_error(404)
            name=self.path.split('/')[-1];n=int(self.headers.get('Content-Length',0))
            if name=='error':results.put((-1,self.rfile.read(min(n,1024))))
            elif name.isdigit() and int(name)<len(jobs) and n==expected:results.put((int(name),self.rfile.read(n)))
            else:return self.send_error(400)
            self.send_response(204);self.end_headers()
    exe=Path(os.environ['LOCALAPPDATA'])/'ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-win64/chrome-headless-shell.exe'
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        th=threading.Thread(target=server.serve_forever,daemon=True);th.start()
        browsers=[];seen=set();start=time.perf_counter()
        try:
            for k in range(workers):
                cmd=[str(exe),'--enable-gpu','--use-angle=d3d11','--force-high-performance-gpu','--disable-background-timer-throttling','--disable-renderer-backgrounding','--force-prefers-reduced-motion','--user-data-dir='+str(P/f'profile{k}'),f'http://127.0.0.1:{server.server_port}{key}?{k}']
                browsers.append(subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW))
            for t in range(len(jobs)):
                i,buf=results.get(timeout=40)
                if i<0:raise RuntimeError(buf)
                assert i not in seen;seen.add(i)
                if sample25:
                    a=torch.from_numpy(np.frombuffer(buf,np.uint8).copy()).cuda().reshape(1280,720,4).flip(0)[:,:,:3]
                    a=a.reshape(5,256,5,144,3).permute(0,2,1,3,4).reshape(25,256,144,3)
                    border=torch.cat([a[:,0],a[:,-1],a[:,:,0],a[:,:,-1]],1)
                    clipped=(border.amax(0)-border.amin(0)).max().item()>6
                    b=torch.nn.functional.interpolate(a.permute(0,3,1,2).float(),size=(192,108),mode='bilinear',align_corners=False)
                    store(i,None if clipped else b.round().byte().permute(0,2,3,1).contiguous().cpu().numpy())
                else:store(i,convert(buf))
                if t==3:steady=time.perf_counter()
                if (t+1)%100==0:print('rendered',t+1,flush=True)
            now=time.perf_counter()
            return dict(workers=workers,windows=len(jobs),seconds=now-start,fps=(len(jobs)-4)*(25 if sample25 else 100)/(now-steady) if len(jobs)>4 else None)
        finally:
            for proc in browsers:
                if proc.poll() is None:proc.terminate()
                proc.wait()
            server.shutdown();th.join()
if __name__=='__main__':
    jobs=json.loads((W/'scale10k/s000.json').read_text())['jobs'][:48]
    results=[]
    for workers in [1,2]:
        rgb=np.empty((len(jobs),25,192,112,12),'uint8')
        s=render(jobs,lambda i,x:rgb.__setitem__(i,x),workers)
        ref=np.load(W/'scale10k/s000.npy',mmap_mode='r')
        s['exact']=all(np.array_equal(ref[i],a) for i,a in enumerate(rgb))
        print(s,flush=True);results.append(s)
        (H/'speed.json').write_text(json.dumps(results,indent=2))

