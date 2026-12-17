import unittest,math
from fractions import Fraction as F
from axiom_gtc.interval_transformer import Interval,exp_negative,erf_positive,gelu,softmax,layernorm,pi_interval
class IntervalTransformerTests(unittest.TestCase):
    def check_float(self,v,z):
        # libm is a numerical cross-check, not the proof.
        self.assertLessEqual(float(v.lo)-1e-14,z);self.assertGreaterEqual(float(v.hi)+1e-14,z)
    def test_transcendentals(self):
        self.check_float(pi_interval(),math.pi)
        for q in (F(0),F(1,10),F(1),F(4),F(8),F(64)):
            self.check_float(exp_negative(q),math.exp(-float(q)))
            if q<=8:self.check_float(erf_positive(q),math.erf(float(q)))
        for q in (F(-4),F(-1,2),F(0),F(1),F(4)):
            self.check_float(gelu(Interval.point(q)),float(q)*.5*(1+math.erf(float(q)/math.sqrt(2))))
    def test_normalization(self):
        x=(F(-1),F(0),F(2));a=tuple(map(Interval.point,x));p=softmax(a)
        for v,q in zip(p,x):self.check_float(v,math.exp(float(q))/sum(math.exp(float(z)) for z in x))
        n=layernorm(a,(F(1),)*3,(F(0),)*3,F(1,100000));m=sum(x)/3;var=sum((v-m)**2 for v in x)/3
        for v,q in zip(n,x):self.check_float(v,float(q-m)/math.sqrt(float(var)+1e-5))
        self.assertLess(Interval.point(F(1,3)).binary32().lo,F(1,3))
