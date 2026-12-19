"""Build the file:// review page without a server or external requests."""
from pathlib import Path
import json
import subprocess
import itertools
from dance_review import JP, KR, PAIR, FUSION, OUT

LABELS = {
 'steps': '侧点收步 交替抬膝 绕弧点地 侧并步 高提膝 后甩脚 踢腿落步 开步律动 交错步 四分转步 前踏回弹 深弓步 开合打点 斜向踢腿 原地站定 半圈转身 整圈转身 横向走位 直线走位 斜向走位 转出回正',
 'torso': '轻弹 换重心 点头侧倾 双拍弹动 侧探 应援摇摆 稳胯 越肩探身 鞠躬起身 弹起转体 慢侧胯 快速侧胯 胯画圈 胸胯隔离 身体波浪 下蹲扭动 沉胯定格 胯画八字 挺胸回弹 胸胯反转 转肩回看 俯身横扫 下沉反弹',
 'arms': '脸侧手势 斜上打点 左右应援 头顶合手 高位挥手 交替上举 绕臂 展臂收拍 交替提手 收放 单臂框头 胸前横切 展开 低位交叠 单臂甩动 大幅回收 错拍定格'
}
CLIPS = [
 ('jp','日式宅舞',JP,'从侧并步到整圈转身，观察提膝、上举和手臂收拍。',1.22),
 ('kr','韩式舞蹈',KR,'从慢侧胯切到快打点，比较胸胯隔离、下蹲扭动和背面八字胯。',1.36),
 ('swap','手势对照',PAIR,'左侧高举，右侧低位交叠。两侧骨盆、膝盖和脚的逐帧轨迹相同。',2.92),
 ('fusion','混合编舞',FUSION,'在连续八拍间加入开合跳与跪姿，检查离地、着地和重新起身。',1.54)
]

def read(name):
    return json.loads((OUT/(name+'.json')).read_text('utf8'))

def build():
    matrix=read('matrix')
    coverage=read('coverage')
    audit=read('audit')
    cells=read('cells')
    vocab=matrix['vocab']
    assert len(cells)==matrix['cells']
    assert all(len(vocab[k])==len(s.split()) for k,s in LABELS.items())
    for i,ops in enumerate(itertools.product(*vocab.values())):
        assert cells[i]['index']==i and list(ops)==cells[i]['ops']
    assert all((OUT/'traces'/f'step{n}.js').exists() for n in range(len(vocab['steps'])))
    icons=OUT/'assets'/'images'
    icons.mkdir(exist_ok=True,parents=True)
    reels=[]
    for name,title,items,description,second in CLIPS:
        plan=read(name+'_left')['plan']
        assert len(plan['phrases'])==len(items)
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss',str(second),'-i',str(OUT/(name+'.mp4')),
                        '-frames:v','1','-q:v','2',str(icons/(name+'.jpg'))],check=True)
        sections=[]
        for p,(step,torso,arm,label) in zip(plan['phrases'],items):
            ops=None
            if torso:
                ops=[vocab[k].index(p[k]['op']) for k in LABELS]
                assert [p[k]['op'] for k in LABELS]==[step,torso,arm]
            sections.append([p['start'],label,ops])
        reels.append(dict(name=name,title=title,description=description,bpm=plan['bpm'],
                          frames=plan['frames'],sections=sections))
    refs={k:{field:v[field] for field in ('reference_motions','windows','metrics')}
          for k,v in coverage['comparison'].items()}
    report=dict(reels=reels,refs=refs,samples=coverage['samples'],matrix=matrix,audit=audit,
                bank=read('cover_bank'),sampling=read('cover_result'),controls=read('cover_controls'),
                labels=[s.split() for s in LABELS.values()],
                cells=[[s['attempt'],s['body'],s.get('peak_deg'),s.get('speed')] for s in cells])
    template=Path(__file__).with_suffix('.html').read_text('utf8')
    data=json.dumps(report,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    page=template.replace('__REPORT__',data)
    dest=OUT/'index.html'
    dest.write_text(page,'utf8')
    print(dest,len(page))

if __name__=='__main__':build()
