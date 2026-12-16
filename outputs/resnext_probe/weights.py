from pathlib import Path
import hashlib,requests,json
H=Path(__file__).resolve().parent
W=H.parents[1]/'work';P=W/'resnext_probe';P.mkdir(exist_ok=True)
model='resnext50_32x4d.a1_in1k'
rev='6960747a0d3ded2779a2ab9dd31f9c9cb3b6d428'
digest='e8ad800ac4441663b9954e82b394528ed084db88f55f48c2acf1ff18cc48d955'
def load():
    dest=P/'model.safetensors'
    if not dest.exists():
        url=f'https://modelscope.cn/models/timm/{model}/resolve/{rev}/'
        for name in ['config.json','model.safetensors']:
            with requests.get(url+name,timeout=60,stream=True) as r:
                r.raise_for_status()
                tmp=P/(name+'.tmp')
                with tmp.open('wb') as f:
                    for part in r.iter_content(2**20):f.write(part)
            if name=='config.json':
                cfg=json.loads(tmp.read_text())
                assert cfg['architecture']+'.'+cfg['pretrained_cfg']['tag']==model
            else:assert hashlib.sha256(tmp.read_bytes()).hexdigest()==digest
            tmp.replace(P/name)
    assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
    return dest
if __name__=='__main__':print(load(),digest)
