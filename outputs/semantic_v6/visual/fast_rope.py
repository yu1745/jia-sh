"""Fused evaluation-only C40 rotary projection. PyTorch CUDA stream, no extra runtime."""
import ctypes as ct
from pathlib import Path
from types import MethodType
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

SRC=r"""
__device__ __forceinline__ float mul(float a,float b) {
    unsigned r=__float_as_uint(__fmul_rn(a,b));
    return __uint_as_float((r+0x7fff+((r>>16)&1)) & 0xffff0000u);
}
extern "C" __global__ void rotary(const unsigned *qkv, const float2 *table, unsigned *out, int heads) {
    // one warp per head, lanes correspond to 32 adjacent bf16 pairs
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int h=(j>>5)%heads, i=(j>>5)/heads, lane=j&31;
    int row=i%6720, batch=i/6720;
    float2 w=table[row*32+lane];
    int dst=((batch*heads+h)*6720+row)*32+lane;
    for(int k=0;k<2;k++){
        unsigned bits=qkv[((3*i+k)*heads+h)*32+lane];
        float a=__uint_as_float(bits<<16), b=__uint_as_float(bits&0xffff0000u);
        float x=__fsub_rn(mul(a,w.x),mul(b,w.y));
        float y=__fadd_rn(mul(a,w.y),mul(b,w.x));
        unsigned r=__float_as_uint(x),s=__float_as_uint(y);
        r+=0x7fff+((r>>16)&1);s+=0x7fff+((s>>16)&1);
        out[k*gridDim.x*blockDim.x+dst]=(r>>16)|(s&0xffff0000u);
    }
}
"""

class Rotary:
    def __init__(self,layer):
        from app.vjepa_2_1.models.utils.modules import rotate_queries_or_keys
        assert layer.d_dim==layer.h_dim==layer.w_dim==20 and layer.interpolate_rope
        assert not layer.has_cls_first and not layer.n_registers and layer.pretrained_grid_size==16
        self.nv=nv=ct.CDLL(str(Path(torch.__file__).parent/'lib/nvrtc64_120_0.dll'))
        self.driver=drv=ct.WinDLL('nvcuda.dll')
        def check(ret):
            if ret:raise RuntimeError('CUDA error '+str(ret))
        prog=ct.c_void_p()
        check(nv.nvrtcCreateProgram(ct.byref(prog),SRC.encode(),b'rotary.cu',0,None,None))
        arch='--gpu-architecture=compute_%d%d'%torch.cuda.get_device_capability()
        check(nv.nvrtcCompileProgram(prog,1,(ct.c_char_p*1)(arch.encode())))
        size=ct.c_size_t()
        check(nv.nvrtcGetPTXSize(prog,ct.byref(size)))
        ptx=ct.create_string_buffer(size.value)
        check(nv.nvrtcGetPTX(prog,ptx))
        check(nv.nvrtcDestroyProgram(ct.byref(prog)))
        self.module=ct.c_void_p();self.kernel=ct.c_void_p()
        check(drv.cuModuleLoadData(ct.byref(self.module),ptx))
        check(drv.cuModuleGetFunction(ct.byref(self.kernel),self.module,b'rotary'))
        t,h,w=layer.separate_positions(torch.arange(6720,device='cuda'),24,14)
        a=torch.zeros(1,1,6720,20,device='cuda',dtype=torch.bfloat16)
        a[...,::2]=1
        with torch.autocast("cuda",dtype=torch.bfloat16):table=[rotate_queries_or_keys(a,v,0,False) for v in (t,h*15/23,w*15/13)]
        self.table=torch.cat(table+[a[...,:4].float()],dim=-1).float().contiguous()

    def __call__(self,qkv):
        b,n,d=qkv.shape
        heads=d//192
        assert qkv.is_contiguous() and qkv.dtype==torch.bfloat16 and n==6720 and heads in (12,16)
        out=torch.empty((2,b,heads,n,64),device=qkv.device,dtype=qkv.dtype)
        args=[ct.c_void_p(t.data_ptr()) for t in (qkv,self.table,out)]+[ct.c_int(heads)]
        ptrs=(ct.c_void_p*4)(*[ct.addressof(a) for a in args])
        assert out.numel()%1024==0
        err=self.driver.cuLaunchKernel(self.kernel,out.numel()//1024,1,1,256,1,1,0,
              ct.c_void_p(torch.cuda.current_stream().cuda_stream),ptrs,None)
        if err:raise RuntimeError('kernel launch error '+str(err))
        return out[0],out[1],qkv.view(b,n,3,heads,64)[:,:,2].transpose(1,2)

def optimize(core):
    op=Rotary(core.blocks[0].attn)
    def forward(self,x,mask=None,T=None,H_patches=None,W_patches=None,return_attn=False):
        assert not self.training and not torch.is_grad_enabled() and not return_attn and mask is None
        assert (T,H_patches,W_patches)==(20,24,14) and not self.proj_drop_prob and not self.is_causal
        q,k,v=op(self.qkv(x))
        out=sdpa(q,k,v).transpose(1,2).reshape(x.shape)
        return self.proj_drop(self.proj(out)),None
    for block in core.blocks:block.attn.forward=MethodType(forward,block.attn)
    return core

