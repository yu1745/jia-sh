import requests,hashlib,onnxruntime as ort
b=requests.get('https://www.modelscope.cn/models/FengDiAI/fengdi-open-mocap-models/resolve/master/yolox-tiny.onnx',timeout=50).content
assert hashlib.sha256(b).hexdigest()=='ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250'
open('yolox.onnx','wb').write(b)
s=ort.InferenceSession('yolox.onnx',providers=['CPUExecutionProvider'])
print([(x.name,x.shape,x.type) for x in s.get_inputs()+s.get_outputs()])
