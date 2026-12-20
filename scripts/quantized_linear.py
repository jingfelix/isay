"""Experimental MPS weight-only quantization using PyTorch 2.8 native ops."""
import torch
from torch import nn
from torch.nn import functional as F

class PackedLinear(nn.Module):
    def __init__(self, weight, bias, bits, device='mps', group_size=32):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.bits, self.group_size = bits, group_size
        n_multiple = 32 if bits == 8 else 8
        n = (self.out_features + n_multiple-1)//n_multiple*n_multiple
        k = (self.in_features + 31)//32*32
        self.padded_k = k
        w = F.pad(weight.detach().float().cpu(), (0,k-self.in_features,0,n-self.out_features))
        if bits == 8:
            scales = w.abs().amax(dim=1).clamp(min=1e-8)/127
            quantized = (w/scales[:,None]).round().clamp(-127,127).to(torch.int8)
            self.register_buffer('packed_weight',quantized.to(device))
            self.register_buffer('scales',scales.to(device,dtype=torch.float16))
        elif bits == 4:
            grouped=w.reshape(n,k//group_size,group_size)
            lo=grouped.amin(dim=-1)
            hi=grouped.amax(dim=-1)
            scale=(hi-lo).clamp(min=1e-6)/15
            zero=lo+8*scale
            q=((grouped-lo[:,:,None])/scale[:,:,None]).round().clamp(0,15).to(torch.uint8).reshape(n,k)
            bytes_packed=((q[:,::2]<<4)|q[:,1::2]).contiguous().to(device)
            packed=torch._convert_weight_to_int4pack(bytes_packed,2)
            self.register_buffer('packed_weight',packed)
            self.register_buffer('scales_and_zeros',torch.stack([scale,zero],dim=-1).transpose(0,1).contiguous().to(device,dtype=torch.float16))
        else:
            raise ValueError(bits)
        self.register_buffer('bias',None if bias is None else bias.detach().to(device,dtype=torch.float16))

    def forward(self,x):
        original_shape=x.shape[:-1]
        x=x.to(torch.float16).reshape(-1,self.in_features)
        if self.padded_k!=self.in_features:
            x=F.pad(x,(0,self.padded_k-self.in_features))
        x=x.contiguous()
        if self.bits==8:
            y=torch._weight_int8pack_mm(x,self.packed_weight,self.scales)
        else:
            y=torch._weight_int4pack_mm(x,self.packed_weight,self.group_size,self.scales_and_zeros)
        y=y[:,:self.out_features]
        if self.bias is not None: y=y+self.bias
        return y.reshape(*original_shape,self.out_features)

class FusedActivationPackedLinear(nn.Module):
    def __init__(self,original,bits,device):
        super().__init__()
        self.activation=original.activation
        self.linear=PackedLinear(original.weight,original.bias,bits,device)
    def forward(self,x):
        from zipvoice.models.modules.scaling import SwooshLForward,SwooshRForward
        if self.activation=='SwooshL': x=SwooshLForward(x)
        elif self.activation=='SwooshR': x=SwooshRForward(x)
        else: raise ValueError(self.activation)
        return self.linear(x)

def quantize_module(model,bits,device,stats=None):
    if stats is None: stats={'linear_layers':0,'fused_layers':0,'quantized_weight_elements':0}
    for name,child in list(model.named_children()):
        if isinstance(child,nn.Linear):
            stats['linear_layers']+=1
            stats['quantized_weight_elements']+=child.weight.numel()
            setattr(model,name,PackedLinear(child.weight,child.bias,bits,device))
        elif type(child).__name__=='ActivationDropoutAndLinear':
            stats['fused_layers']+=1
            stats['quantized_weight_elements']+=child.weight.numel()
            setattr(model,name,FusedActivationPackedLinear(child,bits,device))
        else:
            quantize_module(child,bits,device,stats)
    return model.eval().to(device=device,dtype=torch.float16)

if __name__=='__main__':
    torch.manual_seed(3)
    for bits in [8,4]:
        for shape in [(64,32),(33,35),(1026,64)]:
            weight=torch.randn(*shape)*0.03;bias=torch.randn(shape[0])*0.01
            x=torch.randn(2,7,shape[1],device='mps',dtype=torch.float16)
            layer=PackedLinear(weight,bias,bits)
            y=layer(x)
            reference=F.linear(x,weight.to('mps',dtype=torch.float16),bias.to('mps',dtype=torch.float16))
            error=((y-reference).float().square().mean()/reference.float().square().mean()).sqrt().item()
            print(bits,shape,'relative RMSE',error,flush=True)
            assert error<(0.015 if bits==8 else 0.15),(bits,shape,error)
    print('Native packed INT8 and INT4 kernels passed shape/padding checks.')
