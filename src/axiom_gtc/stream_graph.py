"""One-layer-at-a-time causal graph execution. Only final-token logits are observable."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np


@dataclass(frozen=True)
class Shape:
    width: int = 4096
    heads: int = 32
    hidden: int = 11008
    depth: int = 32
    vocab: int = 32000
    eps: float = 1e-5
    theta: float = 10000.

    def __post_init__(self):
        if (any(type(x) is not int or x<=0 for x in
                (self.width,self.heads,self.hidden,self.depth,self.vocab)) or
                self.width%(2*self.heads) or self.width>8192 or self.hidden>32768 or
                self.depth>80 or self.vocab>131072 or
                not 0 < self.eps < 1 or not 1 <= self.theta <= 1e9):
            raise ValueError("invalid transformer shape")

    @property
    def parameters(self):
        d = self.width
        return 2*self.vocab*d+d+self.depth*(4*d*d+3*d*self.hidden+2*d)


class Generated:
    """Fixed-seed dense matrices. All layers have independent weights."""
    def __init__(self, shape, seed):
        self.shape = shape
        self.seed = seed

    def load(self, name, rows, cols=None):
        if cols is None:
            return np.ones(rows, dtype="f")
        stream = hashlib.sha256(f"{self.seed}/{name}".encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(stream,"little"))
        # Bounded initial values. No dequantization or sparsity at run time.
        a = rng.integers(-127,128,(rows,cols),dtype=np.int8).astype("f")
        a *= np.float32((.45 if "embed" not in name else 1.)/(73.6*np.sqrt(cols)))
        return a


class LocalLlama:
    """Read a bias-free Llama checkpoint with plain RoPE, including grouped KV heads."""
    def __init__(self, directory):
        root = Path(directory).resolve(strict=True)
        cfg = json.loads((root/"config.json").read_text())
        d, heads = cfg["hidden_size"], cfg["num_attention_heads"]
        kv_heads = cfg.get("num_key_value_heads",heads)
        if (cfg["model_type"] != "llama" or type(kv_heads) is not int or kv_heads<1 or heads%kv_heads or
                cfg.get("head_dim",d//heads)*heads != d or cfg["hidden_act"]!="silu" or
                any(cfg.get(k) for k in ("rope_scaling","rope_parameters","attention_bias",
                    "mlp_bias","quantization_config","sliding_window"))):
            raise ValueError("only bias-free Llama with plain RoPE is supported")
        self.shape = Shape(d,heads,cfg["intermediate_size"],cfg["num_hidden_layers"],
                           cfg["vocab_size"],cfg["rms_norm_eps"],cfg.get("rope_theta",10000.))
        self.kv_heads = kv_heads
        self.tied = cfg.get("tie_word_embeddings",False)
        self.parameters = (self.shape.parameters - int(self.tied)*self.shape.vocab*d
                           - self.shape.depth*2*d*(d-kv_heads*(d//heads)))
        self.limit = cfg["max_position_embeddings"]
        mapping = root/"model.safetensors.index.json"
        self.files = json.loads(mapping.read_text())["weight_map"] if mapping.exists() else None
        self.root = root

    def load(self, name, rows, cols=None):
        from safetensors import safe_open
        if name=="lm_head.weight" and self.tied:
            name="model.embed_tokens.weight"
        is_kv=name.endswith((".k_proj.weight",".v_proj.weight"))
        source_rows=(self.kv_heads*(self.shape.width//self.shape.heads) if is_kv else rows)
        file = self.files[name] if self.files else "model.safetensors"
        path = (self.root/file).resolve(strict=True)
        if path.parent != self.root or path.suffix != ".safetensors":
            raise ValueError("invalid local shard")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            w = f.get_tensor(name)
            if tuple(w.shape) != ((source_rows,) if cols is None else (source_rows,cols)) or not w.is_floating_point():
                raise ValueError("wrong checkpoint tensor")
            a = w.float().contiguous().numpy()
            if not np.isfinite(a).all():
                raise ValueError("nonfinite weights")
            if is_kv and self.kv_heads!=self.shape.heads:
                a=np.repeat(a.reshape(self.kv_heads,-1,cols),self.shape.heads//self.kv_heads,axis=0)
                a=a.reshape(rows,cols)
            return a


def norm(x, w, eps):
    return x * np.reciprocal(np.sqrt((x*x).mean(1,keepdims=True)+eps))*w


def rotate(x, cs, sn, spec):
    a,b = np.split(x,2,axis=-1)
    if spec is None:
        return np.concatenate((a*cs-b*sn,b*cs+a*sn),axis=-1)
    def linear(pair, coeff):
        parts = [v if c>0 else -v for c,v in zip(coeff,pair) if c]
        return sum(parts[1:],parts[0]) if parts else np.zeros_like(pair[0])
    out = [np.zeros_like(a), np.zeros_like(a)]
    for left,right,coeff in spec["terms"]:
        t = linear((a,b),left)*linear((cs,sn),right)
        for j,c in enumerate(coeff):
            if c:
                out[j] += t if c>0 else -t
    return np.concatenate(out,axis=-1)


class Execution:
    def __init__(self, cfg, plan, embeddings):
        self.cfg = cfg
        self.plan = plan
        self.x = embeddings[[t for _,t in plan["nodes"]]]
        chain = []
        for i,(parent,_) in enumerate(plan["nodes"]):
            chain.append((chain[parent] if parent>=0 else [])+[i])
        self.ancestors = chain
        pos = np.asarray([len(v)-1 for v in chain], dtype="f")
        h = cfg.width//cfg.heads
        angles = pos[:,None]*cfg.theta**(-np.arange(0,h,2,dtype="f")/h)
        self.cs, self.sn = np.cos(angles)[:,None,:], np.sin(angles)[:,None,:]
        self.elapsed = []
        self.readout = plan["leaves"]

    def layer(self, mats, final):
        begin = clock()
        cfg, x = self.cfg, self.x
        h = cfg.width//cfg.heads
        ids = self.plan["final_queries"] if final else list(range(len(x)))
        spec = self.plan["rotation"]
        z = norm(x,mats["pre"],cfg.eps)
        def heads(v):
            return v.reshape(-1,cfg.heads,h)
        k = rotate(heads(z@mats["k"].T),self.cs,self.sn,spec)
        v = heads(z@mats["v"].T)
        q = rotate(heads(z[ids]@mats["q"].T),self.cs[ids],self.sn[ids],spec)
        att = np.empty_like(q)
        for j,i in enumerate(ids):
            path = self.ancestors[i]
            dot = np.einsum("hd,thd->ht",q[j],k[path])*np.float32(h**-.5)
            p = np.exp(dot-dot.max(1,keepdims=True))
            att[j] = np.einsum("ht,thd->hd",p/p.sum(1,keepdims=True),v[path])
        x = x[ids]+att.reshape(len(ids),-1)@mats["o"].T
        z = norm(x,mats["post"],cfg.eps)
        gate = z@mats["gate"].T
        self.x = x+((gate/(1+np.exp(-gate)))*(z@mats["up"].T))@mats["down"].T
        if final:
            index = {v:i for i,v in enumerate(ids)}
            self.readout = [index[i] for i in self.plan["leaves"]]
        self.elapsed.append(clock()-begin)


def layer_weights(source, i):
    c = source.shape
    d, m = c.width, c.hidden
    def load(key, *shape):
        return source.load(f"model.layers.{i}.{key}.weight", *shape)
    weights = {k:load("self_attn."+k+"_proj",d,d) for k in "qkvo"}
    weights.update(pre=load("input_layernorm",d),post=load("post_attention_layernorm",d),
                   gate=load("mlp.gate_proj",m,d),up=load("mlp.up_proj",m,d),
                   down=load("mlp.down_proj",d,m))
    return weights


def run(source, batch, plans, *, progress=None):
    """Stream one identical layer through all candidates before releasing it."""
    from metrology.causal_audit import verify_graph
    c = source.shape
    if (not plans or not batch or not batch[0] or len(batch)>64 or
            len(batch[0])>min(512,getattr(source,"limit",512)) or
            any(len(row)!=len(batch[0]) or any(type(t) is not int or not 0<=t<c.vocab
                for t in row) for row in batch)):
        raise ValueError("invalid token batch")
    for p in plans:
        verify_graph(batch,p)
    embedding = source.load("model.embed_tokens.weight",c.vocab,c.width)
    states = [Execution(c,p,embedding) for p in plans]
    del embedding
    for i in range(c.depth):
        w = layer_weights(source,i)
        offset = i%len(states)
        for s in states[offset:]+states[:offset]:
            s.layer(w, i+1==c.depth)
        del w
        if progress:
            progress(i+1)
    scale = source.load("model.norm.weight",c.width)
    head = source.load("lm_head.weight",c.vocab,c.width)
    outputs = []
    for s in states:
        start = clock()
        logits = norm(s.x[s.readout],scale,c.eps)@head.T
        s.elapsed.append(clock()-start)
        if not np.isfinite(logits).all():
            raise ArithmeticError("nonfinite model output")
        outputs.append((logits,s.elapsed))
    return outputs
