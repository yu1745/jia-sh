"""Replayable procedural clips, native review renders and held-out transfer set."""
from action_cache_paths import action_cache
from scale_data import encode,encoder,torch,cv2,cache,Selected
from primitive_stream import generate,stream,score,compile_score,skeleton,scale_rig,inspect,measure,rand,np,json,g,BANK
from natural import Renderer
from four_data import recipes
from occlusion_data import check_scene
from pathlib import Path
from scipy.spatial.transform import Rotation
from collections import Counter
import argparse,copy,subprocess
dest=g.out.parent/'primitives';dest.mkdir(parents=True,exist_ok=True)
store=action_cache('primitives');store.mkdir(exist_ok=True,parents=True)
COUNT=64
TEST_SEED=728109
def spec(row):return {k:row[k] for k in ['plan','appearance','quality']}
def replay(description):
 cfg=description['appearance'];plan=description['plan']
 if plan['version']==3:
  from dance_score import compile_plan
  return compile_plan(plan,cfg)
 if plan['version']==2:
  from primitive_v2 import compile_plan
  return compile_plan(plan,cfg)
 rig,_=scale_rig(skeleton(cfg['body']),*cfg['factors'])
 zz=[];qa=[]
 for s in [1,-1][:len(description['quality'])]:
  z,correction=compile_score(plan,rig,s)
  check=inspect(z,rig);check['reach_correction_m']=correction
  if not check['ok'] or correction>.15:raise ValueError(check)
  qa.append(check);zz.append(z)
 return dict(plan=plan,appearance=cfg,quality=qa,motion=np.stack(zz),labels=[measure(rig,z) for z in zz])

def draw(ren,row,index=0,bottom=384):
 cfg=row['appearance'];body=cfg['body'];z=row['motion'][index]
 original,items=ren.load(body);rig,pre=scale_rig(original,*cfg['factors'])
 skinned=copy.copy(rig)
 skinned.matrices=lambda data:pre@rig.matrices(data)
 ren.cache[body]=(skinned,items)
 c=dict(recipes[1238],seed=cfg['room'],aim=.89,height=.89,offset=0.,distance=cfg['distance'],
        theta=cfg['theta'],fov=41.,wear=body,black=False,pants=0.,sleeve=0.,tint=16777215)
 if len(z)>240 or 'shadows' in row:
  # One fixed preview camera for the whole trip. Never recenter at chunk boundaries.
  theta=cfg['theta'];sn,cs=np.sin(theta),np.cos(theta)
  keys=('pelvis','hands','feet','head','knees') if 'shadows' in row else ('pelvis','hands','feet')
  pts=np.concatenate([q[k].reshape(-1,3) for q in row['labels'] for k in keys])
  u=pts@np.array([cs,0,-sn]);depth=pts@np.array([sn,0,cs])
  c['offset']=float((u.min()+u.max())*.5)
  half=np.tan(np.deg2rad(41/2))
  margin=.24 if 'shadows' in row else .17
  c['distance']=max(c['distance'],float(np.max(depth+np.maximum(
      (np.abs(u-c['offset'])+margin)*384/216,np.abs(pts[:,1]-.89)+.21)/half)))
 stride=4 if isinstance(ren,Selected) else 1
 try:
  for t in range(0,len(z),240):
   chunk=z[t:t+240]
   if 'shadows' in row:
    extra=row['shadows'][index,t:t+240]
    c['support_shadows']=np.pad(extra,((0,240-len(extra)),(0,0),(0,0)),mode='edge')
   if len(chunk)<240:chunk=np.pad(chunk,((0,240-len(chunk)),(0,0)),mode='edge')
   x=ren.render(c,data=chunk)
   if stride==1:
    x[:,:4]=x[:,4:8][:,::-1];x[:,-4:]=x[:,-8:-4][:,::-1]
   if bottom<384:
    w=round((bottom-30)*224/384)
    x=np.stack([cv2.resize(pic[30:bottom,112-w//2:112-w//2+w],(224,384)) for pic in x])
   check_scene(x,240//stride)
   yield x[:(len(z)-t+stride-1)//stride]
 finally:ren.cache[body]=(original,items)

def movie(ren,rows,file):
 cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','224x384','-r','30','-i','-',
      '-c:v','libx264','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(file)]
 with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
  for row in rows:
   for frames in draw(ren,row):proc.stdin.write(frames.tobytes())
  proc.stdin.close()
  if proc.wait():raise RuntimeError('Preview encode failed')

def export(args):
 saved=json.loads(Path(args.replay).read_text('utf8')) if args.replay else None
 if args.cell is not None:
  if saved is not None or args.mode or args.force or args.count!=1:
   raise ValueError('--cell replays one audited combination, use it alone with --video or --out')
  from dance_matrix import OUT,replay_cell
  cells=json.loads((OUT/'cells.json').read_text('utf8'))
  if not 0<=args.cell<len(cells):raise ValueError('Combination index outside the audit')
  saved=spec(replay_cell(cells[args.cell]))
 v2=saved['plan']['version']==2 if saved is not None else args.mode is not None
 dance=saved['plan']['version']==3 if saved is not None else args.mode in ('kpop','odottemita','fusion')
 selected=args.mode in ('coverage','uniform_bank')
 if (args.bpm or args.eights or args.interlude) and not dance:raise ValueError('Select a dance mode first')
 home=dest.parent/'dance' if dance or selected else (dest.parent/'primitives_v2' if v2 else dest)
 if selected:home=home/args.mode
 folder=Path(args.out) if args.out else home/'examples'
 folder.mkdir(exist_ok=True,parents=True)
 ren=Renderer(indoor=True) if args.video else None
 try:
  for idx in range(args.count):
   if saved is not None:
    row=replay(saved)
   else:
    forces=dict(k.split('=',1) for k in args.force)
    if dance:
     from dance_score import generate as compose
     if args.pair:raise ValueError('Use version 1 for signed roll pairs')
     breaks={int(k)-1:v for k,v in (s.split('=',1) for s in args.interlude)}
     row=compose(args.seed,args.start+idx,round(args.seconds*30),mode=args.mode,bpm=args.bpm,
                 eights=args.eights,forces=forces,breaks=breaks)
    else:
     row=generate(args.seed,args.start+idx,round(args.seconds*30),forces=forces,paired=args.pair,mode=args.mode)
   stem=f"{row['plan']['seed']}_{row['plan']['index']}"
   path=folder/(stem+'.json')
   path.write_text(json.dumps(spec(row),indent=2,allow_nan=False))
   labels={k:np.stack([r[k] for r in row['labels']]) for k in row['labels'][0]}
   if 'contacts' in row:
    labels.update({'contact_'+k:v for k,v in row['contacts'].items()})
    labels['support_shadows']=row['shadows']
   np.savez_compressed(folder/(stem+'.npz'),motion=row['motion'],**labels)
   if ren:movie(ren,[row],folder/(stem+'.mp4'))
   print(path,flush=True)
 finally:
  if ren:ren.close()

def crop(i):
 r=rand(TEST_SEED,i,'crop')
 return int(r.integers(217,285)) if i%2 else 384
def audit():
 rejects=[];rows=[];sample_ids=np.random.default_rng(515).choice(COUNT,10,replace=False)
 selected=[];ops=Counter();warnings=Counter()
 for i in range(COUNT):
  row=generate(TEST_SEED,i,heldout=True,paired=True,rejects=rejects)
  rows.append(spec(row))
  assert np.max(abs(row['labels'][0]['roll']+row['labels'][1]['roll']))<.01
  if i in sample_ids:selected.append(row)
  for track,events in row['plan']['tracks'].items():
   for event in events:ops[(track if track in ('steps','L','R') else 'scalar')+'/'+event['op']]+=1
  for check in row['quality']:warnings.update(check['warnings'])
 (dest/'transfer.json').write_text(json.dumps(rows,allow_nan=False))
 counts=dict(rejected=Counter(rejects),warnings=warnings,events=ops,review=sample_ids.tolist(),attempts=[r['plan']['attempt'] for r in rows])
 (dest/'summary.json').write_text(json.dumps(counts,indent=2))
 print('gates',counts['rejected'],warnings,'events',sum(ops.values()),flush=True)
 ren=Renderer(indoor=True);pics=[]
 try:
  for row in selected:
   i=row['plan']['index']
   x=np.concatenate(list(draw(ren,row)))
   seq=[]
   for t in (15,48,84,120,158,195,225):
    img=cv2.resize(x[t],(109,187))[:,:,::-1].copy()
    cv2.putText(img,f"{i} {row['labels'][0]['roll'][t]:+.1f}",(2,15),0,.41,(20,255,255),1,cv2.LINE_AA)
    seq.append(img)
   pics.append(np.hstack(seq))
  cv2.imwrite(str(dest/'audit.jpg'),np.vstack(pics))
  movie(ren,selected,dest/'audit.mp4')
 finally:ren.close()

def feature_pair(e,ren,row,bottom):
 x=np.stack([np.concatenate(list(draw(ren,row,s,bottom))) for s in [0,1]])
 z=encode(e,x)
 angles=np.stack([q['roll'] for q in row['labels']])
 assert np.max(np.abs(angles[0]+angles[1]))<.01
 directions=np.stack([Rotation.from_quat(a[:,13:17]*[-1,-1,1,1]).as_matrix()[:,:,0] for a in row['motion']])
 yaw=np.degrees(np.arctan2(-directions[:,:,2],directions[:,:,0])-row['appearance']['theta'])
 return dict(x=z,y=angles/25,crop=np.full(2,bottom<384),body=np.repeat(row['appearance']['body'],2),
             yaw=np.abs((yaw+180)%360-180))

def features():
 rows=json.loads((dest/'transfer.json').read_text())
 assert len(rows)==COUNT
 e=encoder();ren=Selected(indoor=True)
 try:
  for i,desc in enumerate(rows):
   row=replay(desc);bottom=crop(i)
   np.savez(store/f'pair{i}.npz',**feature_pair(e,ren,row,bottom))
   if i%8==0:print(i,flush=True)
 finally:ren.close()

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--seed',type=int,default=142);parser.add_argument('--start',type=int,default=0)
 parser.add_argument('--count',type=int,default=1);parser.add_argument('--seconds',type=float,default=8)
 parser.add_argument('--out');parser.add_argument('--video',action='store_true');parser.add_argument('--pair',action='store_true')
 parser.add_argument('--replay');parser.add_argument('--force',action='append',default=[],metavar='track=op')
 parser.add_argument('--cell',type=int,help='Replay one zero-based combination from dance_matrix.py')
 parser.add_argument('--mode',help='Dance: odottemita, kpop, fusion, coverage, uniform_bank. Support: mixed, floor, rock, or turn,tabletop,hop')
 parser.add_argument('--bpm',type=float)
 parser.add_argument('--eights',type=int,help='Whole eight-counts instead of an excerpt in seconds')
 parser.add_argument('--interlude',action='append',default=[],metavar='NUMBER=op',help='Replace an eight-count, e.g. 4=hop')
 parser.add_argument('--audit',action='store_true');parser.add_argument('--features',action='store_true')
 args=parser.parse_args()
 torch.set_num_threads(2);cv2.setNumThreads(1)
 if args.audit:audit()
 elif args.features:features()
 else:export(args)
