"""Sliding retrieval. No manual motion IDs or boundary labels determine the matches."""
from examples import *
import torch
from torch.nn.functional import normalize

def search():
    plan=json.loads((LOG/'plan.json').read_text())
    rows=[i for i,c in enumerate(plan) if c['variant']<10]
    keys=np.array([plan[i]['id'] for i in rows])
    z=torch.from_numpy(np.load(LOG/'codes.npy',mmap_mode='r')[np.array(rows)+n]).view(len(rows),60,4,8)
    torch.set_num_threads(3)
    records=[]
    for part in range(4):
        # Overlap by 75%. Compare centered shape and its temporal derivatives.
        windows=z[:,:,part].unfold(1,16,4).transpose(2,3).contiguous()
        delta=windows.diff(dim=2)
        center=windows.mean(2,keepdim=True)
        a=normalize((windows-center).flatten(2),dim=-1)
        b=normalize(delta.flatten(2),dim=-1)
        c=normalize(center.flatten(2),dim=-1)
        bank=torch.cat([a*.8,b*.5,c*np.sqrt(.11)],2).flatten(0,1)
        for i in range(part,12,4):
            q=int(delta[i].square().mean((1,2)).argmax())
            sim=(bank@bank[i*windows.shape[1]+q]).view(len(rows),-1)
            sim[keys==keys[i]]=-1
            j,r=divmod(int(sim.argmax()),windows.shape[1])
            def which(k):
                item=plan[rows[k]]
                return [item['id'],item['start']]
            records.append(dict(query=which(i),nearest=which(j),part=part,offset=[q*16,r*16],cosine=float(sim[j,r])))
    dump(LOG/'local_pairs.json',records)
    return records

def main():
    records=search()
    m=Renderer()
    OUT.mkdir(exist_ok=True)
    sections=[]
    try:
        for i,z in enumerate(records):
            a,b=z['offset']
            left=render_pair(m,z['query'])[a:a+64]
            right=render_pair(m,z['nearest'])[b:b+64]
            movie(OUT/f'local{i}.mp4',left,right)
            poster=np.hstack([x[32,:,4:-4,::-1] for x in (left,right)])
            cv2.imwrite(str(OUT/f'local{i}.jpg'),poster)
            part=['躯干','下肢','左臂','右臂'][z['part']]
            sections.append(f"""<figure><video controls loop muted playsinline preload="none" poster="local{i}.jpg" src="local{i}.mp4"></video>
            <figcaption>{part} · 相似度 {z['cosine']:.3f}<br>{z['query'][0]} · 第 {z['query'][1]+a} 帧起　 /　 {z['nearest'][0]} · 第 {z['nearest'][1]+b} 帧起</figcaption></figure>""")
    finally:m.close()
    html=(OUT/'index.html').read_text(encoding='utf8')
    page=html.split('<h1>')[0]+"""<h1>局部动作检索</h1><p>左边为查询片段，右边为其他 VMD 中的相近动作。每组比较标出的部位，其他部位允许不同。连续滑动 64 帧，每次平移 16 帧。<a style="color:inherit" href="index.html">查看整段检索</a></p><main>"""+''.join(sections)+'</main>'+html.split('</main>')[1]
    (OUT/'local.html').write_text(page,encoding='utf8')
if __name__=='__main__':main()
