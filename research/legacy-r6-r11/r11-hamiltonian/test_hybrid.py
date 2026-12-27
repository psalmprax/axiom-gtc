import unittest,numpy as np
from collections import defaultdict
from scipy.sparse.linalg import expm_multiply
from axiom_gtc.hybrid_hamiltonian import HybridHamiltonian,Pauli
from benchmark_hybrid_hamiltonian_r11 import blocks,transform,matrix,forward

def direct_gaussian(terms,initial,k):
    p=[(w,Pauli(x,z)) for w,x,z in terms];current={initial:(1,0)};ph=((1,0),(0,1),(-1,0),(0,-1))
    for _ in range(k):
        out=defaultdict(lambda:[0,0])
        for i,(a,b) in current.items():
            for w,q in p:
                u,v=ph[(q.x&q.z).bit_count()%4];s=-w if (q.z&i).bit_count()&1 else w;j=i^q.x
                out[j][0]+=s*(a*u-b*v);out[j][1]+=s*(a*v+b*u)
        current={i:tuple(z) for i,z in out.items() if any(z)}
    return current
class Tests(unittest.TestCase):
    def test_cross_phase_twist(self):
        # Two commuting but overlapping groups: X1 Z2, X2 Z1; net flip |11> phase is negative.
        t=[(1,1,2),(2,2,1)];h=HybridHamiltonian(2,t)
        self.assertAlmostEqual(h.amplitude(3,.3).real,np.sin(.3)*np.sin(.6))
        self.assertEqual(h.power_amplitude(3,2),(-4,0))
    def test_dependency_merge(self):
        h=HybridHamiltonian(3,[(1,3,0),(2,6,0),(3,5,0)]);c=h.certificate();self.assertEqual(c['global_x_rank'],2);self.assertEqual(len(c['groups']),1);self.assertEqual(c['groups'][0]['route'],'parity-sector')
        self.assertEqual(h.power_amplitude(5,2),(4,0))
    def test_fresh_mixed_differential(self):
        rng=np.random.default_rng(42)
        for seed in range(12):
            n=5;t=[(int(rng.integers(1,4)),int(rng.integers(1<<n)),int(rng.integers(1<<n))) for j in range(10)];b=int(rng.integers(1<<n));h=HybridHamiltonian(n,t,b);v=np.zeros(1<<n,complex);v[b]=1;H=matrix(n,t)
            for time,imag in ((.17,False),(.07,True)):
                ref=expm_multiply((-time if imag else -1j*time)*H,v);got=[h.amplitude(i,time,imag) for i in range(1<<n)];np.testing.assert_allclose(got,ref,rtol=0,atol=1e-12)
            for k in (0,1,2,4):
                ref=direct_gaussian(t,b,k);self.assertEqual([h.power_amplitude(i,k) for i in range(1<<n)],[ref.get(i,(0,0)) for i in range(1<<n)])
    def test_hidden_mixed(self):
        rng=np.random.default_rng(25);t0=[(w,x<<(4*k),z<<(4*k)) for k,tt in enumerate(blocks(8,rng)) for w,x,z in tt];g=[(int(c),int(t)) for c,t in [rng.choice(8,2,replace=False) for _ in range(32)]];tt=transform(t0,g);b=forward(23,g);h=HybridHamiltonian(8,tt,b)
        self.assertEqual({q['route'] for q in h.certificate()['groups']},{'scalar-square','parity-sector'})
        ref=direct_gaussian(tt,b,9);self.assertEqual([h.power_amplitude(i,9) for i in range(256)],[ref.get(i,(0,0)) for i in range(256)])
    def test_cap_and_bad_domain(self):
        with self.assertRaises(ValueError):HybridHamiltonian(3,[(1,8,0)])
        with self.assertRaises(ValueError):HybridHamiltonian(3,[(1,1,0),(2,2,0),(4,3,0)],max_dimension=2)
        h=HybridHamiltonian(3,[(1,1,0)])
        with self.assertRaises(ValueError):h.power_amplitude(1,65)
        with self.assertRaises(ValueError):h.amplitude(1,1000,True)
    def test_actual_code_power(self):
        from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
        from axiom_gtc.parity_hamiltonian import CommutingCSSExponential
        c=rank_exchange_css64();t=[(-1,x,0) for x in c.sx]+[(-1,0,z) for z in c.sz];h=HybridHamiltonian(64,t);r=CommutingCSSExponential(64,t)
        for k in (0,4,8,32):
            for i in (0,c.sx[0],c.sx[0]^c.sx[3],1):self.assertEqual(h.power_amplitude(i,k),(r.power_amplitude(i,k),0))
