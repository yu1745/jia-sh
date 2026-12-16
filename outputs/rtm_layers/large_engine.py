"""Build fixed-size TensorRT encoders for the same YOLOX / RTMPose outputs."""
from extract import W,P,N,onnx,h,T,nh,np,torch,sys
import tensorrt as trt
D=P/'large';D.mkdir(exist_ok=True)
logger=trt.Logger(trt.Logger.ERROR)
def graph(name):
    m=onnx.load(W/(name+'.onnx'));g=m.graph
    g.input[0].type.tensor_type.shape.dim[0].dim_value=N
    del g.value_info[:]
    if name=='yolox':
        for t in g.initializer:
            if t.name in ('493','508','1058','1082','1104'):
                a=nh.to_array(t).copy();a[0]=N;t.CopyFrom(nh.from_array(a,t.name))
        end=next(i for i,t in enumerate(g.node) if '1191' in t.output)
        del g.node[end+1:];del g.output[:]
        g.initializer.append(nh.from_array(np.array(0,dtype=np.int64),'person_idx'))
        g.node.append(h.make_node('Gather',['1191','person_idx'],['person'],axis=2))
        g.output.extend([h.make_tensor_value_info('1189',T.FLOAT,[N,None,4]),h.make_tensor_value_info('person',T.FLOAT,[N,None])])
    else:
        for q in g.output:q.type.tensor_type.shape.dim[0].dim_value=N
        g.output.extend([h.make_tensor_value_info('624',T.FLOAT,[N,768,8,6])])
    from onnxruntime.transformers.float16 import convert_float_to_float16
    return convert_float_to_float16(m,keep_io_types=True,op_block_list=['ReduceSum','Sqrt','Exp','Resize','Div','MatMul'],min_positive_val=1e-7,max_finite_val=65504)
def build(name):
    b=trt.Builder(logger);n=b.create_network(0);p=trt.OnnxParser(n,logger)
    if not p.parse(graph(name).SerializeToString()):
        for i in range(p.num_errors):print(p.get_error(i))
        raise RuntimeError(name)
    cfg=b.create_builder_config();cfg.builder_optimization_level=2
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,1024*1024**2)
    print('compiling',name,flush=True)
    data=b.build_serialized_network(n,cfg)
    assert data is not None
    (D/(name+'.plan')).write_bytes(bytes(data))
    print(name,len(bytes(data)),flush=True)
if __name__=='__main__':
    for name in ['rtm','yolox']:
        if not (D/(name+'.plan')).exists():build(name)
