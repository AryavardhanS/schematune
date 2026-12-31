"""CPU linear-weight quantization. INT4 stores packed nibbles, computes FP32."""
from __future__ import annotations

def pack_int4(weight):
    import torch
    w=weight.detach().float().contiguous()
    scale=w.abs().amax(dim=1,keepdim=True).clamp_min(1e-8)/7
    codes=(w.div(scale).round().clamp(-7,7).to(torch.int16)+8).to(torch.uint8).flatten()
    if codes.numel()%2:codes=torch.cat([codes,torch.zeros(1,dtype=torch.uint8)])
    packed=codes[0::2] | (codes[1::2]<<4)
    return packed,scale

def unpack_int4(packed,scale,shape):
    import torch
    codes=torch.stack([packed&15,packed>>4],dim=1).flatten()[:shape[0]*shape[1]]
    return (codes.reshape(shape).float()-8)*scale

def replace_int4(root):
    import torch
    from torch import nn
    class Int4Linear(nn.Module):
        def __init__(self,source):
            super().__init__()
            p,s=pack_int4(source.weight)
            self.register_buffer("packed",p)
            self.register_buffer("scale",s)
            self.register_buffer("bias",source.bias.detach().float().clone() if source.bias is not None else None)
            self.shape=tuple(source.weight.shape)
        def forward(self,x):
            # Storage compression only: unpack on-the-fly into FP32, no native INT4 kernel.
            w=unpack_int4(self.packed,self.scale,self.shape)
            return torch.nn.functional.linear(x,w,self.bias)
    for name,child in list(root.named_children()):
        if isinstance(child,nn.Linear):setattr(root,name,Int4Linear(child))
        else:replace_int4(child)
    return root

def model_bytes(m):
    """Serialized tensor state bytes; weights only, not process RSS."""
    import io,torch
    b=io.BytesIO();torch.save(m.state_dict(),b)
    return len(b.getvalue())
