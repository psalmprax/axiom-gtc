import unittest
from pathlib import Path
import numpy as np
from axiom_gtc.continuum_causal_head import (frozen_trunk,final_logits,init_head,make_engine,head_forward,loss_grad)
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_polynomial.so'

class HeadTests(unittest.TestCase):
    def test_actual_checkpoint_reconstruction(self):
        p=next((ROOT/'benchmarks/data/qtransformer-checkpoints').glob('hybrid-matched-*.npz'))
        m=FrozenCausalModel(p,'compiled-native')
        tokens=np.random.default_rng(37).integers(27,size=(2,24))
        x,z=frozen_trunk(m,tokens)
        e=make_engine('ry');w=init_head('ry',123,m,warm=True)
        l=final_logits(m,x+head_forward('ry',e,w,z.reshape(-1,32))[0].reshape(x.shape))
        self.assertLess(np.max(abs(l-m(tokens))),1e-10)
    def test_complete_head_loss_gradient(self):
        p=next((ROOT/'benchmarks/data/qtransformer-checkpoints').glob('hybrid-matched-*.npz'))
        m=FrozenCausalModel(p,'compiled-native')
        rng=np.random.default_rng(7309);tokens=rng.integers(27,size=(1,8))
        x,z=frozen_trunk(m,tokens);x=x.reshape(-1,32);z=z.reshape(-1,32);y=rng.integers(27,size=len(x))
        h=1e-5
        for mode in ('phase','wide-phase','ry','gelu','classical-trig'):
            e=make_engine(mode,LIB);w=init_head(mode,764)
            loss,g=loss_grad(m,mode,e,w,x,z,y)
            for k in w:
                for _ in range(4):
                    i=np.unravel_index(rng.integers(w[k].size),w[k].shape)
                    old=w[k][i];w[k][i]=old+h;a=loss_grad(m,mode,e,w,x,z,y)[0]
                    w[k][i]=old-h;b=loss_grad(m,mode,e,w,x,z,y)[0]
                    w[k][i]=old
                    self.assertLess(abs(g[k][i]-(a-b)/(2*h)),3e-8)
if __name__=='__main__':unittest.main()
