from dino_compare import root,subprocess
clips=[
    ('real90',9,'01   /   全身第一段      ·      转身'),
    ('real85',53,'02   /   全身第二段      ·      转身'),
    ('new',104,'03   /   新视频      ·      偏航分歧'),
    ('new',119,'04   /   新视频      ·      走近镜头'),
    ('legs',206,'05   /   下肢出画      ·      偏航分歧'),
    ('legs',260,'06   /   下肢出画      ·      快速跳变')]
cmd=['ffmpeg','-loglevel','error','-y']
filters=[]
for i,(name,start,title) in enumerate(clips):
    cmd+=['-ss',str(start),'-t','5','-i',str(root/(name+'_compare.mp4'))]
    text=title+f'        {start//60:02}分{start%60:02}秒起'
    filters.append(f"[{i}:v]trim=end_frame=150,setpts=N/(30*TB),setsar=1,pad=1808:788:(ow-iw)/2:68:color=0x0d1828,drawtext=fontfile='C\\:/Windows/Fonts/msyhbd.ttc':text='{text}':x=28:y=17:fontsize=26:fontcolor=0xf0f6ff[v{i}]")
    filters.append(f'[{i}:a]atrim=duration=5,asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo,afade=in:d=0.07,afade=out:st=4.88:d=0.12[a{i}]')
filters.append(''.join(f'[v{i}][a{i}]' for i in range(len(clips)))+f'concat=n={len(clips)}:v=1:a=1[v][a]')
subprocess.run(cmd+['-filter_complex',';'.join(filters),'-map','[v]','-map','[a]','-c:v','h264_nvenc','-cq','17','-b:v','0','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-movflags','+faststart',str(root/'highlights.mp4')],check=True)
