import unittest,random
import numpy as np
from axiom_gtc.code_compiled_tensor import PolarCSS,CodeCompiledPhase

class Tests(unittest.TestCase):
    def test_code_and_automorphism(self):
        for l in (2,3,4):
            c=PolarCSS(l);p=c.linear_permutation((3,2,*[1<<i for i in range(2,l)]))
            lm=c.logical_permutation(p)
            for x in range(1<<c.k):
                enc=c.encode(x);self.assertEqual(c.decode(enc),x)
                self.assertEqual(c.decode(enc^1),x)
                self.assertEqual(c.decode(sum(1<<p[j] for j in range(c.n) if enc>>j&1)),
                    __import__('functools').reduce(int.__xor__,(m for i,m in enumerate(lm) if x>>i&1),0))
    def test_dense_independent(self):
        rng=random.Random(632);omega=np.exp(1j*np.pi/4)
        for l in (2,3,4):
            c=PolarCSS(l);s=CodeCompiledPhase(c);D=1<<c.k
            state=np.ones(D,complex)/np.sqrt(D);enc=np.array([c.encode(x) for x in range(D)],dtype=np.uint64)
            for _ in range(9):
                p=c.linear_permutation((3,2,*[1<<i for i in range(2,l)]));s.permute(p)
                # independent physical permutation of every encoded word, then inverse encoding
                ix=[c.decode(sum(1<<p[j] for j in range(c.n) if int(v)>>j&1)) for v in enc]
                state[ix]=state.copy()
                e=[0]+[rng.randrange(8) for j in range(c.n-1)];s.diagonal(e)
                state*=omega**np.array([sum(e[j] for j in range(c.n) if int(v)>>j&1) for v in enc])
            for _ in range(20):
                x,z=rng.randrange(D),rng.randrange(D);ix=np.arange(D)
                ref=np.vdot(state[ix^x],state*np.array([(-1)**((int(i)&z).bit_count()&1) for i in ix]))*1j**((x&z).bit_count())
                self.assertEqual(s.expectation(x,z),s.expectation_dp(x,z))
                self.assertAlmostEqual(complex(s.expectation(x,z)).real,ref.real,places=11)
                self.assertAlmostEqual(complex(s.expectation(x,z)).imag,ref.imag,places=11)
    def test_actual_physical_state_and_legacy_backend(self):
        from axiom_gtc.continuum_phase_features import PhasePolynomial
        c=PolarCSS(3);s=CodeCompiledPhase(c);rng=random.Random(44)
        state=np.zeros(1<<c.n,complex)
        # Explicit independent F-Kronecker encoding of ancilla+logical |+>.
        for x in range(1<<c.n):
            if any(x>>i&1 for i in (1,2,4)):continue
            v=x
            for b in (1,2,4):
                for j in range(c.n):
                    if j&b and v>>j&1:v ^= 1<<(j^b)
            state[v]=1/np.sqrt(1<<(c.k+1))
        for _ in range(7):
            p=c.linear_permutation((3,4,2));s.permute(p)
            ix=[sum(1<<p[j] for j in range(c.n) if x>>j&1) for x in range(1<<c.n)]
            state[ix]=state.copy()
            e=[0]+[rng.choice((1,3,5,7)) for j in range(c.n-1)]
            s.diagonal(e);state*=np.exp(1j*np.pi/4*np.array([sum(e[j] for j in range(c.n) if x>>j&1) for x in range(1<<c.n)]))
        terms=s.logical_phase_terms();obs=[(x,z) for x in range(1<<c.k) for z in range(1<<c.k)]
        plan=PhasePolynomial(c.k,tuple(m for m,e in terms),obs)
        old=plan.evaluate(np.array([[-e*np.pi/4 for m,e in terms]]))[0]
        for (x,z),o in zip(obs,old):
            a,b=c.pauli(x,z);ix=np.arange(1<<c.n)
            ref=np.vdot(state[ix^a],state*np.array([(-1)**((int(i)&b).bit_count()&1) for i in ix]))*1j**((x&z).bit_count())
            self.assertAlmostEqual(complex(s.expectation(x,z)).real,ref.real,places=11)
            self.assertAlmostEqual(o,ref.real,places=11)

    def test_guardrails(self):
        c=PolarCSS(3);s=CodeCompiledPhase(c)
        with self.assertRaises(ValueError):s.diagonal([1]+[0]*7)
        with self.assertRaises(ValueError):s.permute((0,2,1,3,4,5,7,6))
        self.assertEqual(complex(s.expectation(0,0)),1)

if __name__=='__main__':unittest.main()
