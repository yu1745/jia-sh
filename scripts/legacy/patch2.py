from pathlib import Path
p=Path('outputs/vmd6.py')
s=p.read_text().replace('def convert(path,out,weight):','''def displacement(pos,seconds=30.,fade=2.,fps=30):
    """Subtract a trailing mean padded with the initial pose, then taper the end."""
    pos=np.asarray(pos,dtype=float)-pos[0]
    n=len(pos)
    window=max(1,round(seconds*fps))
    acc=np.vstack((np.zeros((1,3)),pos.cumsum(0)))
    j=np.arange(1,n+1)
    centered=pos-(acc[j]-acc[np.maximum(0,j-window)])/window
    def normalize(x):
        scale=np.max(np.abs(x),axis=0)
        scale=np.where(scale>1e-8,scale,1.)
        return x/scale,scale
    norm,scale=normalize(pos)
    result,cs=normalize(centered)
    tail=max(1,min(round(fade*fps),n-1))
    u=np.clip((n-1-np.arange(n))/tail,0,1)
    result*= (u*u*(3-2*u))[:,None]
    return dict(position_norm=norm,position_scale=scale,position_return=result,return_scale=cs)

def convert(path,out,weight,seconds=30.,fade=2.):''').replace("    table=np.column_stack", """    arrays.update(displacement(arrays['position'],seconds,fade))
    info.update(return_seconds=seconds,fade_seconds=fade,position_scale=arrays['position_scale'].tolist(),return_scale=arrays['return_scale'].tolist())
    table=np.column_stack""").replace('    np.savez_compressed',"""    for mode in ('norm','return'):
        table[:,2:5]=arrays['position_'+mode]
        np.savetxt(out/(path.stem+'.'+mode+'.csv'),table,delimiter=',',fmt=['%d']+['%.8f']*7,
            header='frame,time_s,x_'+mode+',y_'+mode+',z_'+mode+',pitch_deg,yaw_deg,roll_deg',comments='')
    np.savez_compressed""").replace('    args=parser.parse_args()',"""    parser.add_argument('--return-seconds',type=float,default=30.)
    parser.add_argument('--fade-seconds',type=float,default=2.)
    args=parser.parse_args()
    if not (np.isfinite([args.return_seconds,args.fade_seconds]).all() and args.return_seconds>=2/30 and args.fade_seconds>=1/30):
        parser.error('Invalid return or fade duration')""").replace('convert(path,args.out,args.torso)','convert(path,args.out,args.torso,args.return_seconds,args.fade_seconds)')
p.write_text(s)
p=Path('outputs/loss_demo.py')
p.write_text(p.read_text().replace("a['position']","a['position_return']"))
p=Path('work/template.html')
s=p.read_text().replace('<select id="coords"', '<select id="units" aria-label="位移尺度"><option value="return">归一化 + 回中</option><option value="norm">仅归一化</option><option value="raw">原始位移</option></select><select id="coords"').replace('位移沿用 MMD 单位','<span id="unitnote"></span>').replace('header{height:78px}', 'header{height:78px}@media(max-width:1060px){header .sub{display:none}header{height:auto;flex-wrap:wrap;padding:10px 0}}').replace('const CLIPS=', 'const MOVES=__MOVES__,CLIPS=')
p.write_text(s)
p=Path('work/app.js')
s=p.read_text().replace('let offset,low,range','''let offset,low,range,rawPoints,xyz,norm=true
function updateUnits(){
 const mode=$('units').value,clip=MOVES[$('clip').value]
 norm=mode!=='raw'
 xyz=norm?new Float32Array(decode(clip[mode])):null
 points=norm?rawPoints.map((_,f)=>V(xyz[f*3],xyz[f*3+1],-xyz[f*3+2]).multiplyScalar(.64).add(V(0,1.04,0))):rawPoints
 $('unitnote').textContent=mode==='return'?'XYZ ±1 · '+clip.seconds+' 秒回中 · 片尾 '+clip.fade+' 秒归零':(norm?'XYZ 按各轴峰值归一化至 [−1, 1]':'位移沿用 MMD 单位')
 line.geometry.dispose();line.geometry=new T.BufferGeometry().setFromPoints(points)
}''').replace('points=Array.from','rawPoints=Array.from').replace(' line.geometry.dispose();line.geometry=new T.BufferGeometry().setFromPoints(points)\n const yaw',' updateUnits()\n const yaw').replace(" $('clip').onchange=load"," $('clip').onchange=load\n $('units').onchange=()=>{updateUnits();show(i)}").replace('let v=data[i*87+idx]*','let v=(norm&&idx<3?xyz[i*3+idx]:data[i*87+idx])*').replace('center.x+=points[j].x','center.x+=rawPoints[j].x').replace('center.z+=points[j].z','center.z+=rawPoints[j].z').replace('Math.max(0,points[i].y','Math.max(0,rawPoints[i].y')
s=s.replace('  cam.position.add(j?V():offset);cam.lookAt(center.clone().add(j?V():offset))','''  if(j&&norm){
   const radius=dist*1.52*Math.max(1,1.03/cam.aspect)
   cam.position.set(Math.sin(az)*Math.cos(el),Math.sin(el),Math.cos(az)*Math.cos(el)).multiplyScalar(radius).add(V(0,1.04,0))
   cam.lookAt(0,1.04,0)
  }else{cam.position.add(j?V():offset);cam.lookAt(center.clone().add(j?V():offset))}''').replace('s.fog.near=r+.4;s.fog.far=r+6','s.fog.near=(j&&norm?cam.position.distanceTo(V(0,1.04,0)):r)+.4;s.fog.far=s.fog.near+5.6')
p.write_text(s)
p=Path('work/moves.py')
p.write_text("""import json,base64,numpy as np
from pathlib import Path
moves={}
for i in [1,3,12]:
 path=Path('../outputs/labels')/str(i)
 info=json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
 with np.load(path.with_suffix('.npz')) as a:
    moves[i]=dict(seconds=info['return_seconds'],fade=info['fade_seconds'])
    for k in ('norm','return'):
        x=a['position_'+k]
        assert abs(x).max()<=1 and not x[0].any()
        if k=='return': assert not x[-1].any()
        moves[i][k]=base64.b64encode(x.astype('<f4').tobytes()).decode()
Path('moves.txt').write_text(json.dumps(moves))
""")
p=Path('work/build.cjs')
p.write_text(p.read_text().replace(".replace('__JS__'",".replace('__MOVES__',()=>read('moves.txt')).replace('__JS__'"))

