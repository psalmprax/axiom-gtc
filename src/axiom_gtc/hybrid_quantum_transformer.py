"""Research-only genuine causal Transformer with optional simulated quantum FFN.

Requires PyTorch for this opt-in experiment. The real-amplitude 8-qubit
RY/CNOT circuit implements the pinned QuantumFeatures architecture and is
fully differentiable in data angles and trainable angles; no physical-QPU claim.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

VOCAB=27
CONTEXT=24
MODEL_DIM=32
HEADS=4
QUBITS=8
FEATURES=23
MAX_CIRCUIT_BATCH=1024


class TorchQuantumFeatures(nn.Module):
    """Merged RY input+first trainable layer, exact statevector and expectations."""
    def __init__(self):
        super().__init__();self.theta=nn.Parameter(torch.randn(16)*.2)
        idx=torch.arange(1<<QUBITS,dtype=torch.long)
        z=torch.stack([1-2*((idx>>(QUBITS-1-q))&1) for q in range(QUBITS)],1).float()
        self.register_buffer('diagonal',torch.cat((z,z[:,:-1]*z[:,1:]),1),persistent=False)
        self.register_buffer('flips',torch.stack([idx^(1<<(QUBITS-1-q)) for q in range(QUBITS)]),persistent=False)
        self.register_buffer('cnots',torch.stack([idx^(((idx>>(QUBITS-1-q))&1)*(1<<(QUBITS-2-q))) for q in range(QUBITS-1)]),persistent=False)

    def _domain(self,x):
        if not isinstance(x,torch.Tensor) or x.ndim!=2 or x.shape[1]!=QUBITS or not 1<=len(x)<=MAX_CIRCUIT_BATCH or not x.is_floating_point():raise ValueError('bounded eight-input floating circuit required')
        if x.dtype!=self.theta.dtype or x.device!=self.theta.device:raise ValueError('circuit dtype/device mismatch')

    @staticmethod
    def _ry(state,q,angle):
        v=state.reshape(len(state),1<<q,2,-1);a,b=v[:,:,0,:],v[:,:,1,:]
        c,s=torch.cos(angle/2),torch.sin(angle/2)
        return torch.stack((c*a-s*b,s*a+c*b),dim=2).reshape(len(state),-1)

    def state(self,x):
        self._domain(x)
        # RY(a) RY(b)=RY(a+b) on each initial wire. Build the resulting
        # separable state directly; all subsequent CNOT/RY are actual gates.
        angle=(math.pi*x/2+self.theta[:8])/2
        pairs=torch.stack((torch.cos(angle),torch.sin(angle)),dim=-1)
        s=torch.ones((len(x),1),dtype=x.dtype,device=x.device)
        for q in range(QUBITS):s=(s[:,:,None]*pairs[:,q,None,:]).reshape(len(x),-1)
        for q in (0,2,4,6,1,3,5):s=torch.index_select(s,1,self.cnots[q])
        for q in range(QUBITS):s=self._ry(s,q,self.theta[QUBITS+q])
        for q in (1,3,5,0,2,4,6):s=torch.index_select(s,1,self.cnots[q])
        return s

    def forward(self,x):
        s=self.state(x);diagonal=(s*s)@self.diagonal
        flip=torch.stack([torch.sum(s*torch.index_select(s,1,p),dim=1) for p in self.flips],dim=1)
        return torch.cat((diagonal,flip),dim=1)


class QuantumFFN(nn.Module):
    def __init__(self,d):
        super().__init__();self.input=nn.Linear(d,8);self.circuit=TorchQuantumFeatures();self.output=nn.Linear(23,d)

    def forward(self,x):
        z=torch.tanh(self.input(x)).reshape(-1,8)
        return self.output(self.circuit(z)).reshape(*x.shape)


class CausalAttention(nn.Module):
    def __init__(self,d,heads):
        super().__init__();self.qkv=nn.Linear(d,3*d);self.out=nn.Linear(d,d);self.heads=heads;self.d=d

    def forward(self,x):
        B,T,D=x.shape
        q,k,v=self.qkv(x).reshape(B,T,3,self.heads,D//self.heads).permute(2,0,3,1,4).unbind(0)
        # PyTorch's causal scaled dot-product self-attention; no future access.
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
        return self.out(y.transpose(1,2).reshape(B,T,D))


class Block(nn.Module):
    def __init__(self,d,heads,ffn):
        super().__init__();self.norm1=nn.LayerNorm(d);self.attn=CausalAttention(d,heads);self.norm2=nn.LayerNorm(d);self.ffn=ffn
    def forward(self,x):
        x=x+self.attn(self.norm1(x));return x+self.ffn(self.norm2(x))


class HybridQuantumTransformer(nn.Module):
    """Two causal decoder blocks, shared architecture except last FFN.

    Quantum mode replaces only the last positionwise FFN with 8-qubit
    variational feature circuit. Classical uses near parameter-matched GELU.
    """
    def __init__(self,mode='classical'):
        super().__init__()
        if mode not in ('classical','hybrid'):raise ValueError('architecture mode')
        self.mode=mode;d=MODEL_DIM
        self.token=nn.Embedding(VOCAB,d);self.position=nn.Embedding(CONTEXT,d)
        self.block1=Block(d,HEADS,nn.Sequential(nn.Linear(d,64),nn.GELU(),nn.Linear(64,d)))
        # Initialize all common parameters before variant branch using same seed.
        self.block2=Block(d,HEADS,nn.Identity());self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,VOCAB)
        self.block2.ffn=QuantumFFN(d) if mode=='hybrid' else nn.Sequential(nn.Linear(d,16),nn.GELU(),nn.Linear(16,d))

    def forward(self,tokens):
        if not isinstance(tokens,torch.Tensor) or tokens.ndim!=2 or tokens.dtype!=torch.long or not 1<=tokens.shape[1]<=CONTEXT or tokens.shape[0]*tokens.shape[1]>MAX_CIRCUIT_BATCH:raise ValueError('bounded token batch')
        pos=torch.arange(tokens.shape[1],device=tokens.device)
        x=self.token(tokens)+self.position(pos)[None,:,:]
        x=self.block1(x);x=self.block2(x)
        return self.head(self.norm(x))
