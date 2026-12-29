"""Numerical and data split checks for R37's independent residual chart."""
import unittest
import numpy as np
from axiom_gtc.r37_split_chart import SplitChartFeatures,initial_chart

class ToyEngine:
    def features(self,x,t):
        z=x+t[:8]
        return np.concatenate((np.sin(z),np.cos(z),np.sin(z[:,:7]+t[8:15])),1)
    def joint_gradient(self,x,t,up):
        z=x+t[:8]
        g=up[:,:8]*np.cos(z)-up[:,8:16]*np.sin(z)
        q=up[:,16:]*np.cos(z[:,:7]+t[8:15])
        g[:,:7]+=q;dt=np.zeros(16);dt[:8]=g.sum(0);dt[8:15]=q.sum(0)
        return g,dt

class SplitChartTests(unittest.TestCase):
    def test_identity_and_parameter_validation(self):
        r=np.random.default_rng(42);x=r.normal(size=(5,8));t=r.normal(size=16);a=ToyEngine();g=SplitChartFeatures(a,a)
        p=initial_chart(t)
        np.testing.assert_array_equal(g.features_with_parameters(x,t,p),np.concatenate((a.features(x,t),a.features(x,t)),1))
        with self.assertRaises(ValueError):g.features_with_parameters(x,t,p[:-1])
    def test_joint_vjp(self):
        r=np.random.default_rng(43);x=r.normal(size=(5,8));t=r.normal(size=16);a=ToyEngine();g=SplitChartFeatures(a,a)
        p=initial_chart(t)+.1*r.normal(size=88);u=r.normal(size=(5,46))
        y=g.gradient_with_parameters(x,t,p,u);eps=1e-6
        for array,grad in zip((x,t,p),y):
            direction=r.normal(size=array.shape);old=array.copy()
            array[:]=old+eps*direction;f1=float((g.features_with_parameters(x,t,p)*u).sum())
            array[:]=old-eps*direction;f0=float((g.features_with_parameters(x,t,p)*u).sum());array[:]=old
            self.assertAlmostEqual((f1-f0)/(2*eps),float((grad*direction).sum()),places=6)


class LearnedCompositionTests(unittest.TestCase):
    def test_exact_marginalization_and_no_labels(self):
        from benchmark_r37_stem_learned_composition import composed_prob,slow_composed,primitive_inputs
        from benchmark_r37_stem_composition import dataset,answer,OPS
        r=np.random.default_rng(42);table=r.random((len(OPS),8,8,3))
        words=np.array(list(__import__('itertools').product((0,1),repeat=3)))
        p=np.prod(np.where(words[None,None,None,:,:],table[:,:,:,None,:],1-table[:,:,:,None,:]),axis=-1)
        raw=dataset();rows=raw[3][:128];got=composed_prob(table,p,rows)
        np.testing.assert_allclose(got[:,1],slow_composed(table,rows),rtol=0,atol=1e-12)
        np.testing.assert_allclose(got.sum(1),1)
        self.assertEqual(primitive_inputs().shape,(1152,18))
    def test_perfect_learned_kernel_control(self):
        from benchmark_r37_stem_composition import dataset,answer,OPS,op
        from benchmark_r37_stem_learned_composition import composed_prob
        table=np.array([[[[(op(o,a,b)>>(2-k))&1 for k in range(3)] for b in range(8)] for a in range(8)] for o in OPS],float)
        words=np.array(list(__import__('itertools').product((0,1),repeat=3)))
        p=np.prod(np.where(words[None,None,None,:,:],table[:,:,:,None,:],1-table[:,:,:,None,:]),axis=-1)
        rows=dataset()[3];got=composed_prob(table,p,rows)
        np.testing.assert_array_equal(got.argmax(1),[answer(r) for r in rows])
if __name__=='__main__':unittest.main()
