"""Paired retrievals from different VMDs, with matched avatar, camera and room."""
from pose_data import *
from native_gl import Renderer
sys.path.insert(0,str(HERE.parent/"native"))
from preview import movie
import cv2
OUT=LOG/'retrieval'
def render_pair(m,c):
    a=recipe(*c,wear='01')
    a.update(seed=42424,bgseed=1592,black=False,sleeve='0',pants='0',tint=16777215,room='ballet',light=16777215,ambient=1.6,key=2.,az=1.2)
    j,s,_=poses(a)
    camera(a,j[s],0.)
    return m.render(a,data=frames(a)[0])
def main():
    OUT.mkdir(exist_ok=True)
    records=json.loads((LOG/'ranking.json').read_text())['examples']
    m=Renderer()
    sections=[]
    try:
        for i,z in enumerate(records):
            left=render_pair(m,z['query']);right=render_pair(m,z['nearest'])
            movie(OUT/f'{i}.mp4',left,right)
            poster=np.hstack([x[110,:,4:-4,::-1] for x in (left,right)])
            cv2.imwrite(str(OUT/f'{i}.jpg'),poster)
            sections.append(f"""<figure><video controls loop muted playsinline preload="none" poster="{i}.jpg" src="{i}.mp4"></video>
            <figcaption>{z['query'][0]} · 第 {z['query'][1]} 帧起　 /　 {z['nearest'][0]} · 第 {z['nearest'][1]} 帧起<br>余弦相似度 {z['cosine']:.3f}</figcaption></figure>""")
    finally:m.close()
    (OUT/'index.html').write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VMD 动作检索</title><style>body{background:#121616;color:#eef3f1;font:15px/1.65 'Microsoft YaHei',sans-serif;max-width:1180px;margin:36px auto;padding:0 16px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:26px 16px}
figure{margin:0}video{width:100%;border-radius:8px;aspect-ratio:9/8}p,figcaption{color:#b0c9be}h1{font-size:26px;margin:0}p{margin:5px 0 22px}</style>
<h1>VMD 动作检索</h1><p>左边为选片队列开头的 12 个原片，右边为其他来源 ID 中最接近的片段。两侧使用相同人物和正面机位。相似度衡量学习到的特征，未校正动作节奏。</p><main>"""+''.join(sections)+
    """</main><script>document.addEventListener('play',e=>document.querySelectorAll('video').forEach(v=>{if(v!==e.target)v.pause()}),true)</script></html>""",encoding='utf8')
if __name__=='__main__':main()
