"""Trainable compressed-hidden-domain causal language model.

All transformer blocks operate at latent width; the vocabulary head is tied
to latent embeddings. No dense reference-width hidden tensor is allocated.
This is a new small-width architecture, not lossless pretrained conversion.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .latent_transformer import LatentBlock
class CompressedLM(nn.Module):
    def __init__(self,vocab,reference_width,latent_width,depth,kv_rank,mlp_rank,max_tokens=512):
        super().__init__()
        if any(type(x) is not int for x in (vocab,reference_width,latent_width,depth,kv_rank,mlp_rank,max_tokens)) or not 2<=vocab<=65536 or not 2<=latent_width<=reference_width<=4096 or not 1<=depth<=32 or not 1<=min(kv_rank,mlp_rank)<=max(kv_rank,mlp_rank)<=latent_width or not 1<=max_tokens<=4096 or vocab*latent_width+depth*latent_width**2>100000000:raise ValueError('architecture budget')
        self.reference_width=reference_width;self.latent_width=latent_width;self.max_tokens=max_tokens
        self.embedding=nn.Embedding(vocab,latent_width);self.position=nn.Embedding(max_tokens,latent_width)
        self.blocks=nn.ModuleList(LatentBlock(latent_width,kv_rank,mlp_rank) for _ in range(depth));self.norm=nn.LayerNorm(latent_width)
    def forward(self,ids):
        if ids.ndim!=2 or ids.dtype not in (torch.int32,torch.int64) or not 1<=ids.shape[1]<=self.max_tokens or ids.numel()*self.embedding.num_embeddings>20000000:raise ValueError('token budget')
        x=self.embedding(ids)+self.position(torch.arange(ids.shape[1],device=ids.device))
        for b in self.blocks:x=b(x)
        return F.linear(self.norm(x),self.embedding.weight)
