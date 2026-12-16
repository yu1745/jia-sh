import torch,onnxruntime as ort,numpy as np,time
print(torch.cuda.get_device_name(0))
if hasattr(ort,'preload_dlls'):ort.preload_dlls()
s=ort.InferenceSession('work/rtm.onnx',providers=[('CUDAExecutionProvider',{'cudnn_conv_algo_search':'HEURISTIC','use_tf32':'0'})])
print(s.get_providers(),s.get_inputs()[0].shape)
x=np.zeros((1,3,256,192),np.float32)
for i in range(52):
 if i==2:t=time.perf_counter()
 s.run(None,{'input':x})
print(50/(time.perf_counter()-t))

