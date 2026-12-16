from pathlib import Path
src=Path('outputs/training/render_real.py').read_text(encoding='utf-8-sig')
src=src[:src.index("if __name__")]
src=src.replace('RTMPose  +  DINOv2','RGB  ·  Motion Token').replace("'全身 · 转身优化' if prefix.startswith('full') else '时序参考帧'","'腿部出画' if wide else '全身视频'").replace('时序参考帧','连续动作').replace('固定世界坐标系','固定参考坐标系')
src=src.replace("name=prefix+'_ros'+('_return' if normalized else '')","name=prefix+'_ros'").replace("'[0:v]format=yuv420p[r];[1:v][r]hstack=inputs=2[v]'","'[0:v]format=yuv420p[r];[1:v]fps=30,setsar=1,pad=iw:852:0:(852-ih)/2:color=0x0d1828[l];[l][r]hstack=inputs=2:shortest=1[v]'").replace("'libx264','-preset','veryfast','-crf','16'","'h264_nvenc','-preset','p4','-rc','vbr','-cq','18','-b:v','0','-t',str(count/30)")
src+="""
if __name__=='__main__':
    prefix=sys.argv[1]
    src=o/(prefix+'.mp4')
    wide='BV1rRh' in prefix
    o=Path(__file__).resolve().parent
    a=np.loadtxt(o/(prefix+'.csv'),delimiter=',',skiprows=1)
    render(a[:,2:8],True)
"""
Path('outputs/sixh/ros.py').write_text(src,encoding='utf8')
