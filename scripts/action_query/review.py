from report import *
import subprocess,base64
def build(large=False):
 if large:
  import expand as dataset
 from restart_rgb import Renderer,recipes
 ren=Renderer(indoor=False)
 jobs=plan()[1080:]
 folder=out
 if large:
  jobs=dataset.plan()[dataset.dev_end:]
  folder=dataset.out
 truth=np.array([j['y'] for j in jobs])
 data=[];rng=np.random.default_rng(864)
 assert len(seeds)==3
 pred={k:np.mean([np.load(folder/f'pred{i}.npz')[k] for i in seeds],axis=0) for k in 'ABCD'}
 if large:
  for k in 'AD':pred[k+'1']=np.mean([np.load(folder/'small'/f'pred{i}.npz')[k] for i in seeds],axis=0)
  if (folder/'long/history37.json').exists():
   for k in 'AD':pred[k+'L']=np.mean([np.load(folder/'long'/f'pred{i}.npz')[k] for i in seeds],axis=0)
 for split in ['test','new']:
  for axis in range(5):
   idx=int(rng.choice([n for n in range(0,len(jobs),2) if jobs[n]['axis']==axis and jobs[n]['split']==split]))
   if large and split=='new':idx=data[axis]['idx']+dataset.half
   j=jobs[idx]
   c=dict(recipes[1238],distance=3.45,aim=.88,height=.95,offset=0.,fov=41.,black=False,sleeve='0',pants='0',tint=16777215,wear=j['body'],theta=j['theta'])
   c.update(j.get('style',{}))
   x=ren.render(c,data=np.tile(np.vstack([motion(j),motion(jobs[idx+1])]),(6,1)))[:40]
   rgb=np.concatenate([x[:20],x[20:]],axis=2)
   assert rgb.shape==(20,384,448,3)
   raw=subprocess.run(['ffmpeg','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','448x384','-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','15','-movflags','frag_keyframe+empty_moov','-f','mp4','-'],input=rgb.tobytes(),capture_output=True,check=True)
   data.append(dict(body=j['body'],idx=idx,axis=axis,video=base64.b64encode(raw.stdout).decode(),
    y=truth[idx:idx+2].tolist(),pred={k:v[idx:idx+2].tolist() for k,v in pred.items()}))
 ren.close()
 html=Path(__file__).with_name('review.html').read_text(encoding='utf8')
 if large:
  html=html.replace('挺胸','胸椎后伸').replace('</select>','<option value="A1">A · 960 片段</option><option value="D1">D · 960 片段</option></select>',1).replace('整段幅度','整段幅度 · 默认 2880 片段')
  html=html.replace('function change(){','function change(keep=false){const prev=keep?v.currentTime:0,paused=keep&&v.paused;').replace('v.playbackRate=.25;v.play().catch','v.currentTime=prev;v.playbackRate=.25;if(!paused)v.play().catch').replace("onchange=change;","onchange=()=>change(true);")
 if 'DL' in pred:
  html=html.replace('</select>','<option value="AL">A · 2880 段 × 1200 步</option><option value="DL">D · 2880 段 × 1200 步</option></select>',1).replace('默认 2880 片段','默认 2880 段 × 400 步')
  html=html.replace('value="DL"','value="DL" selected')
 (folder/'review.html').write_text(html.replace('/*DATA*/null',json.dumps(data)),encoding='utf8')
if __name__=='__main__':build('--large' in sys.argv)
