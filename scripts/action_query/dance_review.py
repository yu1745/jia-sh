"""Paired indoor dance previews. Mark the musical count and synthesize the beat locally."""
from primitive_bank import Renderer,cv2,draw,spec,torch,dest
import dance_score as dance
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
import copy,json,subprocess,wave
from pathlib import Path

OUT=dest.parent/'dance'
SEED=2957
JP=[
 ('side_collect','cute_bounce','cheek_frame','侧并步 · 脸侧手势'),
 ('knee_chime','nod_and_tip','cheer_switch','提膝 · 左右应援'),
 ('bell_touch','weight_exchange','heart_arch','换重心 · 头顶合手'),
 ('heel_flick','spring_turn','sun_relay','后甩脚 · 交替上举'),
 ('toe_ribbon','side_peek','ribbon_loop','点地 · 侧探'),
 ('kick_and_land','cheer_sway','diagonal_pop','踢腿 · 斜上打点'),
 ('full_turn','still_hip_ribbon','sky_wave','整圈转身 · 高位挥手'),
 ('skip_knees','double_spring','star_burst','交替抬膝 · 展臂收拍')]
KR=[
 ('planted','slow_hip_sway','head_hook','慢侧胯 · 单臂框头'),
 ('open_groove','quick_hip_hits','snap_release','快速侧胯 · 收放'),
 ('offset_weave','hip_circle','hip_gate','胯画圈 · 低位交叠'),
 ('quarter_walk','chest_hip_isolation','chest_slice','胸胯隔离 · 侧转'),
 ('long_lunge','body_wave','unfold','弓步 · 身体波浪'),
 ('split_accent','squat_twist','offset_freeze','开合 · 下蹲扭动'),
 ('half_turn','shoulder_lookback','single_whip','半转 · 回看'),
 ('planted','hip_figure_eight','hip_gate','背面 · 胯画八字'),
 ('half_turn','hip_drop_freeze','snap_release','转回 · 沉胯定格'),
 ('diagonal_cut','chest_pop_recoil','wide_recoil','斜踢 · 挺胸回弹')]
PAIR=[('planted',op,'sky_wave',title) for op,title in [
 ('slow_hip_sway','慢侧胯'),('quick_hip_hits','快速侧胯'),('hip_circle','胯画圈'),
 ('squat_twist','下蹲扭动'),('hip_figure_eight','胯画八字'),('still_hip_ribbon','稳胯对照')]]
FUSION=[
 ('side_collect','counter_rib_lock','ribbon_loop','侧并步 · 胸胯反转'),
 ('turn_out','bow_then_reach','single_whip','俯身 · 转出回正'),
 ('jumping_jack','','','开合跳'),
 ('knee_chime','low_rebound_twist','star_burst','提膝 · 下沉反弹'),
 ('kneel','','','单膝到双膝 · 起身'),
 ('diagonal_cut','cheer_sway','heart_arch','斜向踢腿 · 合手')]

def make(i,style,bpm,body,items,paired=False):
    cfg=dict(dance.appearance(SEED,i),body=body,theta=.04,distance=3.30)
    breaks={j:p[0] for j,p in enumerate(items) if not p[1]}
    for attempt in range(24):
        plan=dance.score(SEED,i,style,bpm=bpm,eights=len(items),attempt=attempt,breaks=breaks)
        for j,(step,torso,arms,_) in enumerate(items):
            if j in breaks:continue
            p=plan['phrases'][j]
            for k,op in zip(('steps','torso','arms'),(step,torso,arms)):
                p[k].update(op=op,strength=.92,direction=1 if (j//2)%2==0 else -1)
            p['arms'].update(double=False,follow='both',lag=0 if paired else p['arms']['lag']*.5)
            p['torso'].update(lag=0.,isolation=0,drop=0.,facing=0.,reach=0.)
            if step=='half_turn':p['steps']['direction']=1
            if paired:p['steps']['direction']=1
        a=dance.compile_plan(plan,cfg,False)
        if not a['quality'][0]['ok']:continue
        if paired:
            other=copy.deepcopy(plan)
            for p in other['phrases']:p['arms']['op']='hip_gate'
            b=dance.compile_plan(other,cfg,False)
            if not b['quality'][0]['ok']:continue
            for k in ('roll','knees','feet','pelvis'):
                np.testing.assert_array_equal(a['labels'][0][k],b['labels'][0][k])
        else:b=dict(a,appearance=dict(cfg,theta=1.18))
        return a,b
    raise RuntimeError(f"No valid sample {style}: {a['quality'][0]['reasons']}")

def soundtrack(path,n,bpm):
    # An original synthesized percussion guide, no music recordings.
    rate=48000
    y=np.zeros(n*(rate//30))
    rng=np.random.default_rng(442)
    for k in range(int(np.ceil(n*bpm/900))):
        start=int(round(k*rate*30/bpm))
        if start>=len(y):break
        block=y[start:start+int(.24*rate)];t=np.arange(len(block))/rate
        noise=rng.normal(size=len(t))
        block+=.051*np.exp(-102*t)*np.diff(noise,prepend=0)
        if k%4==0:
            block+=.45*np.exp(-18*t)*np.sin(2*np.pi*(56*t+2.6*(1-np.exp(-53*t))))
        if k%4==2:
            block+=.107*np.exp(-27*t)*noise+.11*np.sin(2*np.pi*187*t)*np.exp(-22*t)
        if k%16==0:
            block+=.16*np.exp(-18*t)*np.sin(2*np.pi*835*t)
    with wave.open(str(path),'wb') as audio:
        audio.setparams((1,2,rate,0,'NONE','NONE'))
        audio.writeframes((y.clip(-.98,.98)*26000).astype('<i2').tobytes())

@lru_cache(maxsize=256)
def text_layer(title,label):
    pic=Image.new('RGBA',(896,768))
    pen=ImageDraw.Draw(pic)
    bold=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',23)
    normal=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
    def tag(x,y,s,font,color):
        width=int(pen.textlength(s,font=font))+30
        pen.rounded_rectangle((x,y,x+width,y+41),12,fill=(10,21,32,205))
        pen.text((x+15,y+19),s,font=font,fill=color,anchor='lm')
    tag(15,14,title,bold,(247,250,255,255))
    tag(463,14,label,normal,(243,251,255,255))
    return np.array(pic)[:57]

def review(ren,name,title,bpm,items,a,b,paired=False):
    for suffix,row in [('_left',a),('_right',b)]:
        (OUT/(name+suffix+'.json')).write_text(json.dumps(spec(row),indent=2,allow_nan=False),'utf8')
    n=len(a['motion'][0])
    wav=OUT/(name+'.wav')
    soundtrack(wav,n,bpm)
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','896x768',
         '-r','30','-i','-','-i',str(wav),'-c:v','libx264','-preset','veryfast','-crf','16',
         '-pix_fmt','yuv420p','-c:a','aac','-b:a','112k','-movflags','+faststart',str(OUT/(name+'.mp4'))]
    if paired:
        both=[a['labels'][0],b['labels'][0]]
        a=dict(a,labels=both);b=dict(b,labels=both)
    left=np.concatenate(list(draw(ren,a)))
    pics=[];t=0
    picks={int(round((j*8+count)*1800/bpm)) for j in range(len(items)) for count in (1.3,3.55,5.25,6.8)}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as video:
        for chunk in draw(ren,b):
            for right in chunk:
                raw=np.hstack([left[t],right])
                if t in picks:pics.append(cv2.resize(raw,(228,196),interpolation=cv2.INTER_AREA))
                frame=cv2.resize(raw,(896,768),interpolation=cv2.INTER_CUBIC)
                j=min(len(items)-1,int((t+.5)*bpm/14400))
                beat=((t+.5)*bpm/1800)%8
                arm='高位挥手' if paired else f'{bpm} BPM'
                label=('低位交叠  ·  ' if paired else '')+items[j][3]
                layer=text_layer(f'{title}   {arm}',f'{j+1:02d}   {label}')
                w=layer[:,:,3:]/255.
                frame[:57]=(1-w)*frame[:57]+w*layer[:,:,:3]
                for panel in [0,448]:
                    cv2.rectangle(frame,(panel+106,712),(panel+342,750),(22,32,43),-1)
                    for k in range(8):
                        color=(89,236,206) if k==int(beat) else (175,192,209)
                        cx=panel+123+29*k
                        if k==int(beat):
                            cv2.circle(frame,(cx,731),12,color,-1,cv2.LINE_AA)
                            cv2.putText(frame,str(k+1),(cx-5,737),0,.51,(15,38,47),2,cv2.LINE_AA)
                        else:cv2.circle(frame,(cx,731),4,color,-1,cv2.LINE_AA)
                video.stdin.write(frame.tobytes());t+=1
        video.stdin.close()
        if video.wait() or t!=n:raise RuntimeError('Preview encode failed')
    cv2.imwrite(str(OUT/(name+'.jpg')),np.vstack([np.hstack(pics[i:i+4]) for i in range(0,len(pics),4)])[:,:,::-1])
    print(name,n,a['quality'][0]['warnings'],flush=True)

def main():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    ren=Renderer(indoor=True)
    try:
        for i,(name,style,title,bpm,body,items) in enumerate([
            ('jp','odottemita','日式宅舞',144,'03',JP),
            ('kr','kpop','韩舞',120,'07',KR),
            ('swap','fusion','同一胯部轨迹',100,'09',PAIR),
            ('fusion','fusion','混合编舞',120,'05',FUSION)]):
            a,b=make(i,style,bpm,body,items,items is PAIR)
            review(ren,name,title,bpm,items,a,b,items is PAIR)
    finally:ren.close()

if __name__=='__main__':main()
