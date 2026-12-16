"""Emit offline HTML player assets from clean video and frame-aligned traces."""
from pathlib import Path
import json,subprocess,re,sys
import numpy as np
H=Path(__file__).resolve().parent
O=H.parent;W=O.parent/'work'
V3=O/'semantic_v3';V4=O/'semantic_v4'
A=H/'assets';A.mkdir(exist_ok=True)
regions_by_clip={
    'hip':[['正面',3,11],['转身',16.5,18.5],['背面',19,27]],
    'occlusion':[['摆胯 1',8.5,11.5],['摆胯 2',48,50.5],['侧身',71.5,73.5]],
}
cfg=json.loads((V4/'seeds_v4.json').read_text(encoding='utf8'))
keys=list(cfg['rules'])
library=[]
def run(*args,**kwargs):
    return subprocess.run(['ffmpeg','-nostdin','-v','error','-y',*map(str,args)],check=True,**kwargs)
def item(key,title,group,detail,n,tracks,src=None,vf=None,rgb=None,thumb=2,regions=None,refresh=False):
    assert re.fullmatch('[a-z0-9_-]+',key) and key not in [r['id'] for r in library]
    dest=A/f'{key}.mp4'
    if refresh or not dest.exists() or '--refresh' in sys.argv:
        temp=A/f'{key}.tmp.mp4'
        codec=['-c:v','h264_nvenc','-preset','p4','-cq','16','-b:v','0','-pix_fmt','yuv420p','-g',30,'-movflags','+faststart']
        if rgb is not None:
            assert rgb.shape==(n,384,224,3)
            run('-f','rawvideo','-pix_fmt','rgb24','-s','224x384','-r','30','-i','-','-vf','scale=448:768:flags=bicubic',*codec,temp,input=rgb.tobytes())
        elif vf:
            run('-i',src,'-vf',vf+',settb=1/30,setpts=N','-r','30','-fps_mode','cfr','-af',f'atrim=duration={n/30:.8f}','-c:a','aac',*codec,temp)
        else:run('-i',src,'-map','0:v:0','-map','0:a?','-c','copy','-movflags','+faststart',temp)
        temp.replace(dest)
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=nb_frames,avg_frame_rate,width,height,duration,codec_name','-of','json',str(dest)]))['streams'][0]
    assert int(info['nb_frames'])==n and info['avg_frame_rate']=='30/1' and info['codec_name']=='h264',info
    run('-ss',thumb,'-i',dest,'-frames:v',1,'-vf','scale=160:-2','-q:v',3,A/f'{key}.jpg')
    data={}
    local=O/f'local_torso/real/{key}.npz'
    v5=O/f'semantic_v5/real/{key}.npz'
    if v5.exists():tracks['V5 预测']=track(v5)
    four=O/f'semantic_v5/four/real/{key}.npz'
    if four.exists():tracks['V5 四机位']=track(four)
    azimuth=O/f'semantic_v5/random360/real/{key}.npz'
    if azimuth.exists():tracks['V5 随机视角']=track(azimuth)
    relative={}
    for label,path in [('V4＋局部',local),('V4＋全图',O/f'local_torso/full/real/{key}.npz')]:
        if not path.exists():continue
        tracks[label]=track(path)
        with np.load(path) as z:
            relative[label]=z['relative_x']
            if 'relative_target' in z:relative['V4 标签']=z['relative_target']
    for name,val in tracks.items():
        a=np.asarray(val)
        assert a.shape==(n,len(keys)+6) and np.isfinite(a).all(),(name,a.shape)
        if name in relative:
            a=np.column_stack([a,relative[name]])
            assert np.isfinite(a).all()
        data[name]=a.astype(float).round(5).tolist()
    (A/f'{key}.js').write_text('window.signals['+json.dumps(key)+']='+json.dumps(data,separators=(',',':'))+';',encoding='utf8')
    library.append(dict(id=key,title=title,group=group,detail=detail,n=n,tracks=list(data),ratio=info['width']/info['height'],audio=src is not None,regions=regions or []))
    print(key,n,','.join(data))
def track(f):
    with np.load(f) as z:
        assert np.array_equal(z['names'],keys)
        return np.column_stack([z['strength'],z['axes']])
def main():
    for key,title,n,src,vf,thumb in [
        ('hip','韩舞扭胯 · 正背面',1020,W/'validation/hip_front_back/source.mp4',r'select=not(mod(n\,2))',5),
        ('first','全身舞蹈 01',2700,O/'BV1FyHX6zEUN_0330-0500.mp4',None,40),
        ('second','全身舞蹈 02',2550,O/'BV1FyHX6zEUN_0735-0900.mp4',None,42),
        ('occlusion','下半身遮挡',8880,O/'BV1rRhGekE4N.mp4','crop=360:480:246:0,pad=360:640:0:0:color=0x808080',20),
        ('wide','横版 · 中央裁切',3727,W/'dino_new30.mp4','crop=594:864:471:0,pad=594:1056:0:96:color=0x808080',12)]:
        old=V4/'real/hip_v3.npz' if key=='hip' else V3/f'real/{key}.npz'
        reg=regions_by_clip.get(key,[])
        item(key,title,'真人验证','无人工激活真值',n,{'V4 预测':track(V4/f'real/{key}.npz'),'V3 预测':track(old)},src,vf,thumb=thumb,regions=reg)
    refs=json.loads((V4/'samples/index.json').read_text(encoding='utf8'))
    pred={v:np.load(W/f'semantic_v4/samples_{v}.npz') for v in ['v4','v3']}
    for k,r in enumerate(refs):
        i=r['row'];clip=W/'semantic_v4/samples'
        z=np.load(clip/f'{i}_trace.npz')
        out={}
        for v,d in pred.items():
            assert d['rows'][k]==i and np.array_equal(d['names'],keys)
            out[v.upper()+' 预测']=np.column_stack([d['q'][k],d['axes'][k]])
        for key,tag in [('q','V4 标签'),('gt','V3 标签')]:
            out[tag]=np.column_stack([z[key][:,:32],z[key][:,-6:]])
        status='训练集' if r['retained'] else '已隔离'
        item('row'+str(i),r['title'],'合成样本',f'{status} · 行 {i} · 人体 {r["person"]}',240,out,rgb=np.load(clip/f'{i}.npy'),refresh=True)
    extra=H/'extra.json'
    if extra.exists():
        for r in json.loads(extra.read_text(encoding='utf8')):
            out={name:track(H/f) for name,f in r['tracks'].items()}
            item(r['id'],r['title'],r.get('group','其他'),r.get('detail',''),len(next(iter(out.values()))),out,H/r['video'],refresh=True,thumb=0)
    schema=[dict(key=k,label=({'hip_twist':'水平扭胯','chest_twist':'扭胸','hip_hike':'单侧提胯'}.get(k,v['label'])),min=v['minimum']) for k,v in cfg['rules'].items()]
    schema.extend(dict(key=k,label=l,min=-1) for k,l in zip(cfg['axes'],['X 前后','Y 左右','Z 高度','Roll 横滚','Pitch 俯仰','Yaw 偏航']))
    schema.append(dict(key='relative_x',label='胯相对肩横摆',min=-1))
    (A/'catalog.js').write_text('window.catalog='+json.dumps(dict(clips=library,schema=schema),ensure_ascii=False)+';window.signals={};',encoding='utf8')
if __name__=='__main__':main()
