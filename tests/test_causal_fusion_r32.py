from pathlib import Path
import numpy as np
import pytest
from axiom_gtc.causal_fusion_r32 import CausalFusionR32,R32ContinuumCausalModel
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/continuum_phase/bin/linux-x86_64'
WEIGHTS=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide/qtransformer-checkpoints-wide-phase.npz'
def test_attention_norm_and_model_precision():
    if not (LIB/'libcausal_fusion_r32.so').exists() or not (LIB/'libphase_factored_r32.so').exists():pytest.skip('optional native binary')
    p=FrozenCausalModel.__new__(FrozenCausalModel);p.w=dict(np.load(WEIGHTS));r=np.random.default_rng(27)
    for vector in (False,True):
        f=CausalFusionR32(WEIGHTS,LIB/'libcausal_fusion_r32.so',vector=vector)
        for n in (1,7,24,31):
            for dtype in (np.float32,np.float64):
                x=r.normal(size=(3,n,32)).astype(dtype)
                a=p.attention(x,'block2.attn');b=f.attention(x,'block2.attn');assert np.max(abs(a-b))<1e-10
                a=p.norm(x,'block2.norm2');b=f.norm(x,'block2.norm2');assert np.max(abs(a-b))<1e-10
    tokens=r.integers(27,size=(5,24));a=R32ContinuumCausalModel(WEIGHTS,'wide-phase',LIB/'libphase_factored_r32.so',route='legacy',legacy_library=LIB/'libphase_polynomial.so')
    b=R32ContinuumCausalModel(WEIGHTS,'wide-phase',LIB/'libphase_factored_r32.so',route='factor_avx512',fusion='vector',fusion_library=LIB/'libcausal_fusion_r32.so')
    x,y=a(tokens),b(tokens);assert np.max(abs(x-y))<1e-10 and np.array_equal(x.argmax(-1),y.argmax(-1))
