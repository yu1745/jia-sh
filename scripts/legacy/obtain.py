import requests,hashlib,pathlib,json
i='AXERA-TECH/RTMPose'
f='rtmpose_m_256x192.onnx'
url='https://www.modelscope.cn/models/'+i+'/resolve/master/'
print(requests.get(url+'README.md').text[:1200])
d=next(d for d in requests.get('https://www.modelscope.cn/api/v1/models/'+i+'/repo/files?Revision=master&Recursive=true').json()['Data']['Files'] if d['Path']==f)
print(d)
b=requests.get(url+f,timeout=60).content
assert hashlib.sha256(b).hexdigest()==d['Sha256']
pathlib.Path('work/rtm.onnx').write_bytes(b)
pathlib.Path('work/rtm.json').write_text(json.dumps(d))
import onnxruntime as ort
s=ort.InferenceSession('work/rtm.onnx',providers=['CPUExecutionProvider'])
print([(x.name,x.shape,x.type) for x in s.get_inputs()+s.get_outputs()])
