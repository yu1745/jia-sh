"""Local WebGL capture to atomic RGB shards. Benchmark mode writes to scratch only."""
from pathlib import Path
import cv2,numpy as np,torch,os,time,subprocess,json,threading,uuid,sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';os.chdir(W);P=W/'spatial26b';P.mkdir(exist_ok=True)
def build(mode):
    s=Path('scale10k/scene.js').read_text(encoding='utf-8-sig')
    s=s.replace('if(k===99)return renderer.domElement', 'if(k===99)window.drawDone=performance.now();if(k===99)return renderer.domElement')
    if mode!='png':
        s=s.replace("return renderer.domElement.toDataURL('image/png').split(',')[1]",'''{
            const gl=renderer.getContext()
            const dst=window.pixels||(window.pixels=new Uint8Array(1440*2560*4))
            gl.readPixels(0,0,1440,2560,gl.RGBA,gl.UNSIGNED_BYTE,dst)
            return dst
        }''')
        s=s.replace("play(false);if(window.curr!==id)","if(window.curr!==id)")
        s=s.replace("    $('modelInfo').textContent='Rocketbox · '+key","")
        s=s.replace('resize();load();new ResizeObserver(resize).observe(stage)','resize();load()')
        s=s.replace('renderer.setPixelRatio(1);renderer.setSize(L*10,A*10,false)','if(renderer.domElement.width!==L*10){renderer.setPixelRatio(1);renderer.setSize(L*10,A*10,false)}')
        s=s.replace('const pelvis=rigs[wear].bones.Pelvis','const cfg=window.cfg;if(f===0){const pelvis=rigs[wear].bones.Pelvis').replace('const cfg=window.cfg\n  let idx=0','let idx=0')
        s=s.replace('const k=f-cfg.start,L=144','}const scene=scenes[0];const k=f-cfg.start,L=144')
    if mode=='sample25':
        # Render the 25 samples actually consumed by RTMPose into a 5 by 5 target.
        s=s.replace('const k=f-cfg.start,L=144','const k=(f-cfg.start)/4,L=144')
        s=s.replace('(k%10)*L,y=(9-Math.floor(k/10))*A','(k%5)*L,y=(4-Math.floor(k/5))*A')
        s=s.replace('L*10','L*5').replace('A*10','A*5').replace('k===99','k===24')
        s=s.replace('1440*2560*4','720*1280*4').replace('0,0,1440,2560,gl','0,0,720,1280,gl')
        assert '(f-cfg.start)/4' in s and '720,1280,gl' in s and '(k%5)' in s
    (P/'scene.js').write_text(s,encoding='utf8')
    builder=Path('scale10k/build.cjs').read_text().replace('scale10k/','spatial26b/')
    (P/'build.cjs').write_text(builder)
    subprocess.run(['node',str(P/'build.cjs')],check=True)
def resize(raw):
    a=raw.permute(0,3,1,2)
    a=torch.nn.functional.interpolate(a.float(),size=(192,108),mode='bilinear',align_corners=False)
    a=torch.nn.functional.pad(a,(2,2,0,0),value=127)
    return a.permute(0,2,3,1).reshape(25,4,192,112,3).permute(0,2,3,1,4).reshape(25,192,112,12).round().byte().cpu().numpy()
def capture(jobs,output,mode,workers):
    build(mode)
    torch.zeros(1,device='cuda').cpu()
    page=(P/'page.html').read_bytes()
    key='/'+uuid.uuid4().hex
    received=set();rawdiff=[];edge=[]
    def convert(i,buf):
        rgba=np.frombuffer(buf,np.uint8).reshape(2560,1440,4)
        if mode=='compare':
            ref=cv2.imread(str(P/f"ref{i}.png"))
            rawdiff.append(cv2.norm(ref,rgba[::-1,:,2::-1],cv2.NORM_INF))
        a=torch.from_numpy(rgba.copy()).cuda().flip(0)[:,:,:3].reshape(10,256,10,144,3).permute(0,2,1,3,4).reshape(100,256,144,3)
        border=torch.cat([a[:,0],a[:,-1],a[:,:,0],a[:,:,-1]],1)
        if (border.amax(0)-border.amin(0)).max().item()>6:edge.append(i)
        output[i]=resize(a)
        received.add(i)
    class Handler(BaseHTTPRequestHandler):
        protocol_version="HTTP/1.1"
        def log_message(self,*a):pass
        def do_GET(self):
            if self.path!=key:return self.send_error(404)
            self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(page)));self.end_headers();self.wfile.write(page)
        def do_POST(self):
            pre=key+'/'
            if not self.path.startswith(pre) or not self.path[len(pre):].isdigit():return self.send_error(400)
            i=int(self.path[len(pre):]);n=1440*2560*4
            if i>=len(jobs) or int(self.headers.get('Content-Length',0))!=n:return self.send_error(400)
            start=time.perf_counter()
            buf=self.rfile.read(n)
            mid=time.perf_counter()
            convert(i,buf)
            if i<4:print('read,convert',i,mid-start,time.perf_counter()-mid,flush=True)
            self.send_response(204);self.end_headers()
    todo=P/'todo.json';todo.write_text(json.dumps(jobs))
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        th=threading.Thread(target=server.serve_forever,daemon=True);th.start()
        try:
            s=subprocess.check_output(['node',str(H/'worker.cjs'),f'http://127.0.0.1:{server.server_port}{key}',mode,str(workers),str(todo)],text=True)
        finally:server.shutdown();th.join()
    stats=json.loads(s.strip().splitlines()[-1])
    if mode!='png':assert len(received)==len(jobs)
    if rawdiff:stats['raw_max_diff']=max(rawdiff)
    stats['edges']=sorted(edge)
    return stats
def bench():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    jobs=json.loads((W/'scale10k/s000.json').read_text())['jobs'][:32]
    out=np.empty((len(jobs),25,192,112,12),'uint8')
    ref=np.load(W/'scale10k/s000.npy',mmap_mode='r')
    results=[]
    for mode,n in [('png',1)]:
        s=capture(jobs,out,mode,n)
        if mode!='png':
            s['exact']=all(np.array_equal(ref[i],a) for i,a in enumerate(out))
            s['mae']=float(np.mean([cv2.norm(ref[i].reshape(-1),a.reshape(-1),cv2.NORM_L1)/a.size for i,a in enumerate(out)]))
        print(s,flush=True);results.append(s)
        (H/'png_benchmark.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':bench()
