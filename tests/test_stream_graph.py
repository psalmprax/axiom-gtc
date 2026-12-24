import unittest
import numpy as np
from axiom_gtc.stream_graph import Generated, Shape, run
try:
    from scientia_x.causal_compiler import root, improve
    from metrology.causal_audit import verify_graph
except ModuleNotFoundError as e:
    if e.name not in ("scientia_x","metrology"):
        raise
    root=None


def dense_reference(source, tokens):
    """Separate batched causal implementation, including a separate rotation."""
    c=source.shape
    d,h=c.width,c.width//c.heads
    a=source.load("model.embed_tokens.weight",c.vocab,d)[np.asarray(tokens)]
    n=a.shape[1]
    angle=np.arange(n)[:,None]/c.theta**(np.arange(0,h,2)/h)
    cs,sn=np.cos(angle).astype("f"),np.sin(angle).astype("f")
    def rope(x):
        r=x.reshape(len(tokens),n,c.heads,h)
        first,last=r[...,:h//2],r[...,h//2:]
        return np.concatenate([first*cs[None,:,None,:]-last*sn[None,:,None,:],
                               first*sn[None,:,None,:]+last*cs[None,:,None,:]],axis=-1).transpose(0,2,1,3)
    def norm(x,w):
        return x/np.sqrt(np.mean(x*x,-1,keepdims=True)+c.eps)*w
    for i in range(c.depth):
        def w(name,r,k=None):
            return source.load(f"model.layers.{i}.{name}.weight",r,k)
        z=norm(a,w("input_layernorm",d))
        q,k=[rope(z@w("self_attn."+m+"_proj",d,d).T) for m in "qk"]
        v=(z@w("self_attn.v_proj",d,d).T).reshape(len(tokens),n,c.heads,h).transpose(0,2,1,3)
        score=q@k.transpose(0,1,3,2)/np.float32(np.sqrt(h))
        score=np.where(np.tril(np.ones((n,n),dtype=bool)),score,-np.inf)
        p=np.exp(score-score.max(-1,keepdims=True))
        att=((p/p.sum(-1,keepdims=True))@v).transpose(0,2,1,3).reshape(len(tokens),n,d)
        a=a+att@w("self_attn.o_proj",d,d).T
        z=norm(a,w("post_attention_layernorm",d))
        g=z@w("mlp.gate_proj",c.hidden,d).T
        a=a+(g/(1+np.exp(-g))*(z@w("mlp.up_proj",c.hidden,d).T))@w("mlp.down_proj",d,c.hidden).T
    return norm(a[:,-1],source.load("model.norm.weight",d))@source.load("lm_head.weight",c.vocab,d).T


@unittest.skipIf(root is None,"SCIENTIA-X and MAG-GRAV required")
class GraphTests(unittest.TestCase):
    def test_graph_against_dense_reference(self):
        for seed in (12,13):
            source=Generated(Shape(32,4,48,3,53),seed)
            for batch in ([[1,2,7,5],[1,2,8,5],[1,2,7,5]],[[1,2],[8,2]],[[1],[1],[2]]):
                plans=[root(batch)]
                for _ in range(3):
                    plans.append(improve(plans[-1]))
                expected=dense_reference(source,batch)
                for out,times in run(source,batch,plans):
                    np.testing.assert_allclose(out,expected,rtol=2e-5,atol=2e-5)
                    self.assertEqual(len(times),4)
    def test_reject_invalid(self):
        source=Generated(Shape(32,4,48,2,53),12)
        with self.assertRaises(ValueError):
            run(source,[[53]], [root([[53]])])
        p=improve(improve(root([[1,2],[1,3]])))
        p["final_queries"]=[1]
        with self.assertRaises(ValueError):
            run(source,[[1,2],[1,3]],[p])
