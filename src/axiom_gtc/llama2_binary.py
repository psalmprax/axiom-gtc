"""Offline loader for the legacy little-endian FP32 llama2.c checkpoint format."""
import math
from pathlib import Path
import struct
import numpy as np
from .stream_graph import Shape


class Llama2Binary:
    def __init__(self, path):
        path = Path(path)
        with path.open("rb") as stream:
            header = stream.read(28)
        if len(header) != 28:
            raise ValueError("truncated llama2.c header")
        width, hidden, layers, heads, groups, signed_vocab, limit = struct.unpack("<7i", header)
        self.shape = Shape(width, heads, hidden, layers, abs(signed_vocab))
        if not 1 <= groups <= heads or heads % groups or not 1 <= limit <= 1_000_000:
            raise ValueError("invalid grouped attention or context size")
        self.limit = limit
        self.tensors = {}
        values = np.memmap(path, mode="r", dtype="<f4", offset=28)
        cursor = 0

        def take(*shape):
            nonlocal cursor
            size = math.prod(shape)
            if cursor + size > values.size:
                raise ValueError("incomplete checkpoint")
            tensor = values[cursor:cursor + size].reshape(shape)
            cursor += size
            return tensor

        vocab = abs(signed_vocab)
        head_width = width // heads
        kv_width = groups * head_width
        embed = take(vocab, width)
        self.tensors["model.embed_tokens.weight"] = embed
        for key, shape in [
            ("input_layernorm", (width,)), ("self_attn.q_proj", (width, width)),
            ("self_attn.k_proj", (kv_width, width)), ("self_attn.v_proj", (kv_width, width)),
            ("self_attn.o_proj", (width, width)), ("post_attention_layernorm", (width,)),
            ("mlp.gate_proj", (hidden, width)), ("mlp.down_proj", (width, hidden)),
            ("mlp.up_proj", (hidden, width)),
        ]:
            for layer in range(layers):
                tensor = take(*shape)
                if key in ("self_attn.q_proj", "self_attn.k_proj"):
                    # Map adjacent real/imaginary rotary pairs to split-half RoPE.
                    tensor = tensor.reshape(-1, head_width//2, 2, width).transpose(0, 2, 1, 3)
                if key in ("self_attn.k_proj", "self_attn.v_proj"):
                    tensor = np.repeat(tensor.reshape(groups, head_width, width), heads//groups, axis=0)
                if key.startswith("self_attn"):
                    tensor = tensor.reshape(width, width)
                self.tensors[f"model.layers.{layer}.{key}.weight"] = tensor
        self.tensors["model.norm.weight"] = take(width)
        self.parameters = cursor
        take(limit, head_width)  # Legacy rotary tables are computed by the runtime.
        self.tensors["lm_head.weight"] = embed if signed_vocab > 0 else take(vocab,width)
        if signed_vocab < 0:
            self.parameters += vocab*width
        if cursor != values.size or not np.isfinite(values).all():
            raise ValueError("invalid checkpoint size or nonfinite weights")

    def load(self, name, rows, cols=None):
        tensor = self.tensors[name]
        if tensor.shape != ((rows,) if cols is None else (rows, cols)):
            raise ValueError(f"shape mismatch for {name}")
        return tensor
