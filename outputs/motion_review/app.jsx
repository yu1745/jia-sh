import {useState as state,useEffect as effect,useLayoutEffect,useRef as ref,useMemo} from 'react'
import {createRoot} from 'react-dom/client'
import {Waveform,FilmStrip,SlidersHorizontal,Eye,EyeSlash,Play,Pause,SkipBack,SkipForward,ArrowsOut,ArrowsIn,Repeat,SpeakerHigh,SpeakerSlash,Check,ArrowCounterClockwise,Keyboard,DotsSixVertical,MagnifyingGlass,X,CaretDown,PushPin,Clock,Plus,Minus,Stack,ArrowsLeftRight} from '@phosphor-icons/react'
const {clips,schema}=window.catalog, fps=30
const candidate='V6 C40',control='C40 去六轴',pure='C40 纯动作'
const hasHeading=src=>src===candidate||src===control
const isC40=s=>window.c40?.tracks.includes(s)
const medium='纯动作 M',large='纯动作 L'
const scalePage=document.documentElement.dataset.model==='scale'&&window.c40?.tracks.includes(large)
const indoor='室内纯动作',indoorPage=document.documentElement.dataset.model==='indoor'&&isC40(indoor)
const startTrack=indoorPage?indoor:scalePage?large:candidate,startRef=indoorPage||scalePage?pure:control
const c40Page=indoorPage||scalePage||document.documentElement.dataset.model==='c40'||new URLSearchParams(location.search).has('v6')
if(window.c40){
 schema.push({key:'hip_heading_deg',label:'骨盆朝向',min:-1})
 clips.filter(c=>window.c40.keys.includes(c.id)).forEach(c=>{
   c.tracks.push(...window.c40.tracks)
   if(c.id==='hip')c.regions.splice(1,0,['放手后',11,16.5])
 })
}
const supports=(src,i)=>isC40(src)?i<32||(hasHeading(src)&&i===39):i<39
const groups=[['胯部',[13,2,15,14,16,17]],['胸肩与躯干',[7,0,6,22,21,31,4,5,1]],['高度与律动',[3,18,19,20,8,9]],['腿部与重心',[25,26,27,30]],['手臂',[11,12,23,24]],['整体运动',[10,28,29]],['六轴输出',[32,33,34,35,36,37]]]
const local='V4＋局部', comparison=[38,2,13,15]
groups[0][1].splice(2,0,38)
const basics=[13,7,2,15], presets=[['胸胯',basics],['局部',comparison],['律动',[3,18,19,20,8]],['手臂',[11,12,23,24]],['六轴',groups.at(-1)[1]]]
if(window.c40)groups.find(([name])=>name==='整体运动')[1].push(39)
const colors=['#73ebc2','#f6bd73','#93ccff','#ec9fc0','#d3db8b','#e2bbf6']
const verticalByDefault=new Set([3,8,12,15,18,19,20,21,24,25,34])
const downward=new Set([3,18])
const barModes=[['auto','自动'],['horizontal','横条'],['vertical','竖条']]
const fmt=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t%60)).padStart(2,'0')
const clamp=(x,lo,hi)=>Math.max(lo,Math.min(x,hi))
function saved(k,init){
 const [v,set]=state(()=>{try{let s=localStorage.getItem('dance.'+k);return s===null?init:JSON.parse(s)}catch{return init}})
 effect(()=>{try{localStorage.setItem('dance.'+k,JSON.stringify(v))}catch{}},[v])
 return [v,set]
}
function Btn({title,onClick,children,active=false,cls='',...props}){return <button type="button" className={'icon '+cls+(active?' active':'')} title={title} aria-label={title} onClick={onClick} {...props}>{children}</button>}
function Choice({children,label,value,onChange}){return <label className="choice"><select aria-label={label} value={value} onChange={e=>onChange(e.target.value)}>{children}</select><CaretDown size={12}/></label>}
function Library({clip,pick,close}){
 return <aside className="library"><div className="section-title"><FilmStrip size={19}/>视频库 <small>{clips.length}</small><Btn title="收起视频库" onClick={close}><X/></Btn></div>
 <div className="scroll grow">{Array.from(new Set(clips.map(c=>c.group))).map(g=><section key={g}><h3>{g}</h3>{clips.filter(c=>c.group===g).map(c=><button key={c.id} onClick={()=>pick(c)} aria-current={c.id===clip.id} className="clip">
 <img src={'assets/'+c.id+'.jpg'} alt="" loading="lazy"/><div><strong>{c.title}</strong><small>{fmt(c.n/fps)} <span>·</span> {c.n} 帧</small></div>{c.id===clip.id&&<Waveform size={17} weight="bold"/>}</button>)}</section>)}</div></aside>
}
function Picker({src,chosen,set,close,zoom,setZoom,reset,visible,show,mode,setMode,custom}){
 const [search,query]=state(''),[only,filter]=state(false)
 const toggle=i=>{set(chosen.includes(i)?chosen.filter(k=>i!==k):[...chosen,i]);show(true)}
 const found=groups.map(([g,ids])=>[g,ids.filter(i=>supports(src,i)&&(!only||chosen.includes(i))&&(g+schema[i].label+schema[i].key).toLowerCase().includes(search.trim().toLowerCase()))]).filter(g=>g[1].length)
 const options=isC40(src)?[presets[0],['转身',hasHeading(src)?[10,39,13,7]:[10,13,7]],presets[2],presets[3],['扭胯',[13,2,16,3]]]:presets
 return <aside className="picker"><div className="section-title"><SlidersHorizontal size={19}/>画面叠加 <small>{chosen.length}</small><Btn title="收起动作列表" onClick={close}><X/></Btn></div>
 <div className="picktop"><div className="search"><MagnifyingGlass size={17}/><input aria-label="搜索动作" placeholder="搜索动作或轴" value={search} onChange={e=>query(e.target.value)}/>{search&&<Btn title="清除搜索" onClick={()=>query('')}><X/></Btn>}</div>
 <div className="presets">{options.map(([p,ids])=><button key={p} className={String(ids)===String(chosen)?'selected':''} title={'切换为'+p+'组合'} onClick={()=>{set(ids);show(true);query('');filter(false)}}>{p}</button>)}</div>
 <div className="filter"><button onClick={()=>filter(!only)} aria-pressed={only}>{only?'查看全部':'只看已选'} · {chosen.length}</button><button onClick={()=>set([])}>清空</button></div></div>
 <div className="scroll grow">{found.map(([g,ids])=><section key={g}><h3>{g}</h3><div className="choices">{ids.map(i=>{let j=chosen.indexOf(i);return <button key={i} role="checkbox" aria-checked={j>=0} onClick={()=>toggle(i)} style={{'--c':colors[j%colors.length]}} title={schema[i].key}><span>{j>=0&&<Check size={12} weight="bold"/>}</span>{schema[i].label}</button>})}</div></section>)}{!found.length&&<p className="empty">{search?'没有匹配的动作':'尚未选择动作'}</p>}</div>
 <div className="modes"><span>条形方向</span>{barModes.map(([key,label])=><button key={key} aria-pressed={!custom&&key===mode} onClick={()=>setMode(key)}>{label}</button>)}</div>
 <div className="overlay-tools"><Btn title="缩小字级" onClick={()=>setZoom(Math.max(.75,zoom-.125))}><Minus/></Btn><span>{Math.round(zoom*100)}%</span><Btn title="放大字级" onClick={()=>setZoom(Math.min(1.75,zoom+.125))}><Plus/></Btn><Btn title="重置叠加位置与大小" onClick={reset}><ArrowCounterClockwise/></Btn><Btn title="切换叠加显示" active={visible} onClick={()=>show(!visible)}>{visible?<Eye/>:<EyeSlash/>}</Btn></div></aside>
}
function normalized(v,i){
 if(i===37||i===39)return (((v+180)%360+360)%360-180)/180
 return clamp(v/(i===35?48:i===36?85:1),-1,1)
}
function number(v,i){
 if(!Number.isFinite(v))return '—'
 const angular=i>=35&&i<=37||i===39
 return (v>=0?'+':'')+v.toFixed(angular?1:2)+(angular?'°':'')
}
function Overlay({chosen,frame,data,source,other,pos,setPos,zoom,ratio,stage,vertical,flip}){
 const box=ref(null),drag=ref(null)
 const layout=()=>{
  const b=box.current,s=stage.current;if(!b||!s)return
  const w=s.clientWidth,h=s.clientHeight,bw=b.offsetWidth,bh=b.offsetHeight
  const x=pos?pos[0]*(w-bw):(w-Math.min(w,h*ratio))/2-bw*.47
  b.style.transform='translate('+clamp(x,3,w-bw-3)+'px,'+clamp(pos?pos[1]*(h-bh):h*.16,3,h-bh-3)+'px)'
 }
 useLayoutEffect(()=>{layout();let ob=new ResizeObserver(layout);ob.observe(stage.current);ob.observe(box.current);return ()=>ob.disconnect()},[pos,ratio,zoom,chosen,other])
 const now=data[source][frame],columns=chosen.filter(vertical)
 const cols=columns.length===4?2:Math.min(3,columns.length)
 function down(e){const b=box.current.getBoundingClientRect();drag.current=[e.clientX-b.left,e.clientY-b.top];e.currentTarget.setPointerCapture(e.pointerId)}
 function move(e){if(!drag.current)return
   const s=stage.current.getBoundingClientRect(),b=box.current
   setPos([clamp((e.clientX-s.left-drag.current[0])/Math.max(1,s.width-b.offsetWidth),0,1),clamp((e.clientY-s.top-drag.current[1])/Math.max(1,s.height-b.offsetHeight),0,1)])
 }
 function bar(i,v,ghost=false){
   if(!Number.isFinite(v))return <span className="track" style={{visibility:'hidden'}}/>
   const signed=schema[i].min<0,down=downward.has(i)&&vertical(i)
   const a=Number.isFinite(v)?normalized(v,i):0
   return <span className={'track '+(signed?'signed ':'')+(down?'down ':'')+(ghost?'ghost':'')}><i style={{transform:(vertical(i)?'scaleY(':'scaleX(')+a+')'}}/></span>
 }
 function reading(i){
   const v=now[i],v2=other&&data[other][frame][i],vert=vertical(i)
   return <button key={i} style={{'--c':colors[chosen.indexOf(i)%6]}} className={'reading '+(vert?'vert':'horiz')} title={schema[i].label+' · 点击切换为'+(vert?'横条':'竖条')} onClick={()=>flip(i)}>
    <div><i/>{schema[i].label}</div><b>{number(v,i)}</b>{other&&<b>{number(v2,i)}</b>}
    <span className="meters">{bar(i,v)}{other&&bar(i,v2,true)}</span></button>
 }
 return <div ref={box} className={'hud '+(other?'dual ':'')+(cols===3?'triple':'')} style={{fontSize:(14*zoom)+'px','--hud-size':(14*zoom)+'px','--cols':cols}}>
 <div className="handle" onPointerDown={down} onPointerMove={move} onLostPointerCapture={()=>drag.current=null} title="拖动调整位置，双击复位" onDoubleClick={()=>setPos(null)}><DotsSixVertical size="1.25em" weight="bold"/><b>{source}</b>{other&&<b>{other}</b>}</div>
 <div className="readings scroll">{chosen.filter(i=>!vertical(i)).map(reading)}
 {!!cols&&<div className={'verticals '+(cols===1?'solo':'')}>{columns.map(reading)}</div>}</div></div>
}
function Scope({data,source,other,chosen,clip,frame,seek,region}){
 const canvas=ref(null)
 useLayoutEffect(()=>{
   const c=canvas.current
   function paint(){
    const w=c.clientWidth,h=c.clientHeight,d=window.devicePixelRatio||1
    c.width=w*d;c.height=h*d;const ctx=c.getContext('2d');ctx.scale(d,d)
    ctx.fillStyle='#1b2227';ctx.fillRect(0,0,w,h)
    if(region){ctx.fillStyle='#214038';ctx.fillRect(region[1]*fps/clip.n*w,0,(region[2]-region[1])*fps/clip.n*w,h)}
    ctx.fillStyle='#3b4549';ctx.fillRect(0,h/2,w,1)
    if(!data)return
    for(const src of [other,source].filter(Boolean)){
     ctx.globalAlpha=src===source?.91:.52;ctx.setLineDash(src===source?[]:[3,3])
     chosen.forEach((i,j)=>{ctx.beginPath();ctx.strokeStyle=colors[j%6];ctx.lineWidth=1.35
      const a=data[src];if(!Number.isFinite(a[0][i]))return
      for(let f=0;f<a.length;f++){
       const x=f/(a.length-1)*w,y=h/2-normalized(a[f][i],i)*(h/2-3)
       if(!f||((i===37||i===39)&&Math.abs(normalized(a[f-1][i],i)-normalized(a[f][i],i))>1))ctx.moveTo(x,y);else ctx.lineTo(x,y)
      }ctx.stroke()
     })
    }
   }
   const ob=new ResizeObserver(paint);ob.observe(c);paint();return()=>ob.disconnect()
 },[clip,chosen,data,source,other,region])
 return <div className="scope"><canvas ref={canvas}/><div className="needle" style={{left:frame/(clip.n-1)*100+'%'}}/><input aria-label="视频进度" type="range" min={0} max={clip.n-1} value={frame} onChange={e=>seek(+e.target.value)}/></div>
}

function App(){
 const [clip,select]=state(()=>clips.find(c=>c.id===location.hash.slice(1))||clips[0])
 const inspect=new URLSearchParams(location.search).has('local')&&clip.tracks.includes(local)
 const main5=new URLSearchParams(location.search).has('v5')&&clip.tracks.includes('V5 预测')
 const four=new URLSearchParams(location.search).has('four')&&clip.tracks.includes('V5 四机位')
 const azimuth=new URLSearchParams(location.search).has('azimuth')&&clip.tracks.includes('V5 随机视角')
 const v6=c40Page&&clip.tracks.includes(candidate)
 const [stored,setChosen]=saved(indoorPage?'indoorChosen':scalePage?'scaleChosen':c40Page?'c40Chosen':azimuth?'azimuthChosen':inspect?'localChosen':main5?'v5Chosen':'chosen',azimuth?[10,37,13,7]:inspect?comparison:basics),[zoom,setZoom]=saved('zoom',1),[pos,setPos]=saved('position',null)
 function set(ids){
   if(ids===comparison&&clip.tracks.includes(local)){source(local);compare('V4 预测')}
   else if(ids.includes(38)&&!chosen.includes(38)&&!second&&!['V4 标签',local].includes(src)&&clip.tracks.includes(local))compare(local)
   setChosen(ids)
 }
 const [mode,orient]=saved('mode','auto'),[overrides,override]=saved('orientations',{})
 const vertical=i=>overrides[i]??(mode==='vertical'||(mode==='auto'&&verticalByDefault.has(i)))
 function flip(i){
  const next={...overrides}
  if(i in next)delete next[i];else next[i]=!vertical(i)
  override(next)
 }
 const [lib,library]=state(innerWidth>=1100),[pan,picker]=state(innerWidth>=810)
 const initialSource=v6?startTrack:azimuth?'V5 随机视角':four?'V5 四机位':main5?'V5 预测':inspect||stored.includes(38)&&clip.tracks.includes(local)?local:clip.tracks[0]
 const initialComparison=v6?startRef:azimuth?'V5 四机位':four?'V5 预测':inspect||main5?'V4 预测':''
 const [src,source]=state(initialSource),[second,compare]=state(initialComparison),[vis,show]=state(true)
 const chosen=useMemo(()=>stored.filter(i=>supports(src,i)),[stored,src])
 const [data,load]=state(null),[err,error]=state(''),[ready,setup]=state(false)
 const [play,playing]=state(false),[rate,speed]=state(1),[muted,mute]=state(true)
 const [loop,repeat]=state(true),[region,range]=state(null),[frame,update]=state(0),[full,fs]=state(false),[help,tips]=state(false)
 const video=ref(),stage=ref(),player=ref(),next=ref(0),bounds=ref(null)
 const jump=(n,keep=false)=>{
   n=clamp(Math.round(n),0,clip.n-1)
   if(region&&!keep&&(n<region[1]*fps||n>=region[2]*fps))range(null)
   next.current=n;update(n)
   if(video.current)video.current.currentTime=(n+.1)/fps
 }
 const toggle=()=>{const v=video.current;if(!v||!ready)return
   if(!v.paused)v.pause();else{if(frame>=clip.n-1)jump(0);v.play().catch(e=>{if(e.name!=='AbortError')error('播放失败，请重试')})}}
 const step=d=>{video.current.pause();jump(next.current+d)}
 const fullscreen=async()=>{if(document.fullscreenElement)await document.exitFullscreen();else await player.current.requestFullscreen()}
 bounds.current=region
 const pick=c=>{
   if(innerWidth<1100)library(false)
   if(clip.id===c.id)return
   video.current.pause();playing(false);update(0);next.current=0;range(null);error('');setup(false);load(null)
   const backToC40=c40Page&&!clip.tracks.includes(candidate)&&c.tracks.includes(candidate)
   source(backToC40?startTrack:c.tracks.includes(src)?src:c.tracks[0]);compare(backToC40?startRef:c.tracks.includes(second)&&c.tracks.includes(src)?second:'')
   select(c);try{history.replaceState(null,'','#'+c.id)}catch{}
 }
 effect(()=>{
   const change=()=>fs(!!document.fullscreenElement)
   document.addEventListener('fullscreenchange',change);return()=>document.removeEventListener('fullscreenchange',change)
 },[])
 effect(()=>{
   let active=true
   function accept(){
    if(!active)return
    const a=window.signals[clip.id]
    if(a&&window.c40?.data[clip.id])Object.assign(a,window.c40.data[clip.id])
    if(!a||clip.tracks.some(k=>a[k]?.length!==clip.n))return error('激活数据与视频帧数不符')
    load(a)
   }
   function getScript(url){
     return new Promise((ok,fail)=>{const js=document.createElement('script');js.src=url;js.onload=ok;js.onerror=fail;document.head.append(js)})
   }
   const pending=[]
   if(!window.signals[clip.id])pending.push(getScript('assets/'+clip.id+'.js'))
   if(clip.tracks.includes(candidate)&&!window.c40.data[clip.id])pending.push(getScript('assets/c40/'+clip.id+'.js'))
   Promise.all(pending).then(accept).catch(()=>active&&error('找不到对应的激活数据'))
   const v=video.current
   let id
   const cb=v.requestVideoFrameCallback?.bind(v)
   const frameAt=t=>{
     if(!active||v.seeking)return
     let n=clamp(Math.round(t*fps),0,clip.n-1)
     const r=bounds.current
     if(r&&!v.paused&&n>=r[2]*fps){n=r[1]*fps;v.currentTime=(n+.1)/fps}
     next.current=n;update(n)
   }
   function tick(_,info){
     if(!active)return
     if(!v.paused)frameAt(info?info.mediaTime:Math.floor(v.currentTime*fps)/fps)
     id=cb?cb(tick):requestAnimationFrame(tick)
   }
   tick()
   return()=>{active=false;if(cb)v.cancelVideoFrameCallback(id);else cancelAnimationFrame(id)}
 },[clip])
 effect(()=>{video.current.playbackRate=rate},[rate,clip,ready])
 const keys=ref()
 keys.current=e=>{
   if(e.target.closest('input,select,textarea')&&!e.target.matches('[type="range"]'))return
   if(e.metaKey||e.ctrlKey||e.altKey)return
   if(help){if(e.key==='Escape')tips(false);return}
   const action={Space:toggle,ArrowLeft:()=>step(e.shiftKey?-fps:-1),ArrowRight:()=>step(e.shiftKey?fps:1),KeyH:()=>show(!vis),KeyF:fullscreen,KeyM:()=>mute(!muted),Escape:()=>{if(innerWidth<1100)library(false);if(innerWidth<810)picker(false)}}[e.code]
   if(action){e.preventDefault();action()}
 }
 effect(()=>{const h=e=>keys.current(e);window.addEventListener('keydown',h);return()=>window.removeEventListener('keydown',h)},[])
 const [width,size]=state(innerWidth)
 effect(()=>{function resize(){size(innerWidth);if(innerWidth<1100)library(false);if(innerWidth<810)picker(false)}
   window.addEventListener('resize',resize);return()=>window.removeEventListener('resize',resize)
 },[])
 const blocked=width<1100&&lib||width<810&&pan
 return <><header className="flex items-center">
 <div className="brand"><Waveform weight="bold" size={27}/>动作回放</div>
 <Btn title="视频库" active={lib} onClick={()=>{library(!lib);if(innerWidth<810)picker(false)}}><FilmStrip/></Btn>
 <div className="heading"><b>{clip.title}</b><span>{isC40(src)?'连续 40 帧 · '+(src===indoor?'纯动作 S · 随机室内与落地校正':src===candidate?'动作优先 · 独立朝向头':src===control?'动作、朝向与掩码恢复':src===large?'纯动作 L · 1,999 万参数':src===medium?'纯动作 M · 595 万参数':src===pure?'纯动作 S · 112 万参数':'动作与六轴联合训练')+' · — 表示无此信号':chosen.includes(38)?'胯相对肩横摆 · 画面向右为正 · — 表示无此信号':clip.detail}</span></div>
 <Btn title="键盘快捷键" cls="desktop" onClick={()=>tips(true)}><Keyboard/></Btn>
 <Btn title="选择动作" active={pan} onClick={()=>{picker(!pan);if(innerWidth<1100)library(false)}}><SlidersHorizontal/></Btn></header>
 <main>{blocked&&<div className="scrim" onClick={()=>{library(false);if(innerWidth<810)picker(false)}}/>}
 {lib&&<Library clip={clip} close={()=>library(false)} pick={pick}/>}
 <div className="workspace" ref={player}>
 <div className="toolbar">
 <Choice value={src} label="主数据" onChange={v=>{if(v===second)compare(src);source(v)}}>{clip.tracks.map(v=><option key={v}>{v}</option>)}</Choice>
 <ArrowsLeftRight size={16} color="#85909b"/>
 <Choice value={second} label="对照数据" onChange={compare}><option value="">添加对照</option>{clip.tracks.filter(v=>v!==src).map(v=><option key={v}>{v}</option>)}</Choice>
 <span className="grow"/>
 <Btn title={vis?'隐藏叠加 H':'显示叠加 H'} active={vis} onClick={()=>show(!vis)}>{vis?<Eye/>:<EyeSlash/>}</Btn>
 <Btn title="复位叠加层" onClick={()=>{setPos(null);setZoom(1);show(true)}}><ArrowCounterClockwise/></Btn>
 </div>
 <div className="stage" ref={stage}>
 <video key={clip.id} ref={video} src={'assets/'+clip.id+'.mp4'} muted={muted} loop={loop&&!region} playsInline preload="auto" onClick={toggle}
 onLoadedData={()=>setup(true)} onPlay={()=>playing(true)} onPause={()=>playing(false)}
 onEnded={()=>{playing(false);update(clip.n-1);next.current=clip.n-1}}
 onError={()=>error('无法播放视频，请用 Chrome 或 Edge 打开网页')}/>
 {(!ready||!data||err)&&<div className="status">{err||'正在读取视频与动作数据…'}</div>}
 {vis&&ready&&data&&!!chosen.length&&<Overlay chosen={chosen} data={data} frame={frame} source={src} other={second} pos={pos} setPos={setPos} zoom={zoom} ratio={clip.ratio} stage={stage} vertical={vertical} flip={flip}/>}
 {vis&&!chosen.length&&<button className="pick-empty" onClick={()=>{if(full)document.exitFullscreen();picker(true)}}>选择要观察的动作</button>}
 </div>
 <footer><div className="timebar">
 <span className="time">{fmt(frame/fps)}<small>.{String(Math.floor(frame%fps*100/fps)).padStart(2,'0')}</small> <em>/ {fmt(clip.n/fps)}</em></span>
 <div className="marks">{clip.regions.map(r=><button key={r[0]} aria-pressed={region===r} onClick={()=>{if(region===r)range(null);else{range(r);jump(r[1]*fps,true)}}} title={r[1]+' – '+r[2]+' 秒循环'}>{r[0]}</button>)}</div>
 <span className="frame">{frame+1} / {clip.n} 帧</span></div>
 <Scope {...{data,source:src,other:second,chosen,clip,frame,seek:jump,region}}/>
 <div className="controls">
 <div><Btn title="循环播放" active={loop||!!region} onClick={()=>{if(region){range(null);repeat(false)}else repeat(!loop)}}><Repeat/></Btn>
 <Btn title={clip.audio?'切换声音 M':'合成样本无音频'} disabled={!clip.audio} onClick={()=>mute(!muted)}>{muted||!clip.audio?<SpeakerSlash/>:<SpeakerHigh/>}</Btn></div>
 <div className="transport"><Btn title="上一帧 ←" onClick={()=>step(-1)}><SkipBack weight="fill"/></Btn>
 <Btn title={play?'暂停':'播放'} cls="play" disabled={!ready||!data} onClick={toggle}>{play?<Pause weight="fill"/>:<Play weight="fill"/>}</Btn>
 <Btn title="下一帧 →" onClick={()=>step(1)}><SkipForward weight="fill"/></Btn></div>
 <div><Choice label="播放速度" value={rate} onChange={v=>speed(Number(v))}>{[.25,.5,.75,1,1.5,2].map(n=><option value={n} key={n}>{n}×</option>)}</Choice>
 <Btn title="全屏 F" onClick={fullscreen}>{full?<ArrowsIn/>:<ArrowsOut/>}</Btn></div>
 </div></footer>
 </div>
 {pan&&<Picker src={src} chosen={chosen} set={set} close={()=>picker(false)} zoom={zoom} setZoom={setZoom} reset={()=>{setZoom(1);setPos(null)}} visible={vis} show={show} mode={mode} custom={chosen.some(i=>i in overrides)} setMode={v=>{orient(v);override({})}}/>}
 </main>
 {help&&<div className="help" onClick={()=>tips(false)}><div role="dialog" aria-label="操作说明" onClick={e=>e.stopPropagation()}><div className="section-title">操作说明<Btn title="关闭" onClick={()=>tips(false)}><X/></Btn></div>
 <p>勾选多个动作，拖动浮层标题调整位置。点击浮层里的单项可切换横竖条。低位与下沉向下增长，起身向上增长。彩色为主数据，灰白色和时间轴虚线表示对照。</p>
 <p>动作值保留方向，绝对值表示强度。平移为归一化幅度，旋转单位为度。点击正面、转身、背面可循环该片段。</p>
 {window.c40?.tracks.includes(indoor)&&<p>室内纯动作与 C40 纯动作都使用 S 模型和同一份冻结的 ViT-B。室内版训练样本更换了房间，并加入落地校正和动态投影。</p>}
 {window.c40?.tracks.includes(large)&&<p>C40 纯动作是小型基线。纯动作 M 和 L 只扩大动作网络。三者使用相同的冻结视频编码器和 32 项动作监督。</p>}
 {window.c40&&<p>V6 C40 主学 32 种动作，独立辅助头估计骨盆朝向。C40 去六轴用旧预测头联合估计动作和朝向。C40 联合保留六轴监督，C40 纯动作只学动作。骨盆朝向是相机坐标下的辅助估计，与六轴的语义偏航不同。</p>}
 {['空格|播放或暂停','←  →|逐帧查看','Shift + ← / →|跳转一秒','H|显示或隐藏浮层','F|全屏','M|静音'].map(s=><div className="key" key={s}><b>{s.split('|')[0]}</b>{s.split('|')[1]}</div>)}</div></div>}
 </>
}
createRoot(document.getElementById('root')).render(<App/>)

