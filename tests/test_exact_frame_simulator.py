"""Dense independent numerical small controls and exact structure invariants."""
from random import Random
from collections import Counter
import math
import json,subprocess,sys,tempfile
from pathlib import Path
import unittest
import numpy as np

from axiom_gtc.exact_frame_simulator import ExactFrameSimulator,FactoredFrameSimulator,Cyclo,CONE,CZERO,Pauli

SINGLE={
    'H':np.array([[1,1],[1,-1]],complex)/np.sqrt(2),
    'X':np.array([[0,1],[1,0]],complex),
    'Y':np.array([[0,-1j],[1j,0]],complex),
    'Z':np.diag([1,-1]),'S':np.diag([1,1j]),'SDG':np.diag([1,-1j]),
    'T':np.diag([1,np.exp(1j*np.pi/4)]),'TDG':np.diag([1,np.exp(-1j*np.pi/4)])}


def dense(n,gates):
    a=np.zeros(1<<n,complex);a[0]=1
    for op,*q in gates:
        out=np.zeros_like(a)
        for i,v in enumerate(a):
            if op in SINGLE:
                for t in (0,1):out[(i&~(1<<q[0]))|(t<<q[0])]+=SINGLE[op][t,i>>q[0]&1]*v
            elif op in ('CX','CNOT','CCX'):
                out[i^(1<<q[-1]) if all(i>>j&1 for j in q[:-1]) else i]+=v
            elif op in ('CZ','CCZ'):
                out[i]+=v*(-1 if all(i>>j&1 for j in q) else 1)
            elif op=='SWAP':
                out[i^((1<<q[0])|(1<<q[1])) if (i>>q[0]^i>>q[1])&1 else i]+=v
            else:raise ValueError(op)
        a=out
    return a


def dense_expect(a,x,z):
    p=(x&z).bit_count()&3
    return sum(a[i^x].conjugate()*(1j)**((p+2*((z&i).bit_count()&1))&3)*v for i,v in enumerate(a))


class TestExactFrame(unittest.TestCase):
    def test_exact_cyclotomic_and_phase_controls(self):
        w=Cyclo((0,1,0,0));self.assertEqual(w*w*w*w,Cyclo((-1,0,0,0)))
        self.assertEqual(w*w.conjugate(),CONE)
        self.assertEqual(Cyclo((2,0,0,0),1),CONE)
        self.assertEqual(Cyclo((1,-1,0,1)).real_sign(),-1)
        self.assertEqual(Cyclo((-1,1,0,-1)).real_sign(),1)
        with self.assertRaises(ValueError):w.real_sign()
        self.assertTrue(Pauli(1,1,1).hermitian())
        self.assertFalse(Pauli(1,1,0).hermitian())
        for cls in (ExactFrameSimulator,FactoredFrameSimulator):
            s=cls(2).run([('H',0),('CX',0,1)])
            self.assertEqual(s.pauli_expectation(3,3),Cyclo((-1,0,0,0)))
            self.assertEqual(s.pauli_expectation(3,0),CONE)
            self.assertEqual(s.pauli_expectation(0,3),CONE)
            self.assertEqual(s.norm_squared(),CONE)
            s=cls(1).run([('H',0),('T',0)])
            self.assertEqual(s.pauli_expectation(1,1),Cyclo((0,1,0,-1),1))
            s.gate('TDG',0);self.assertEqual(s.pauli_expectation(1,0),CONE)
            self.assertEqual(s.pauli_expectation(1,1),CZERO)
            with self.assertRaises(ValueError):s.pauli_expectation(1,1,p=0)

    def test_random_dense_phase_sensitive(self):
        rng=Random(1706)
        for n in (3,4,5):
            for seed in range(8):
                gates=[]
                for _ in range(31):
                    op=rng.choice(tuple(SINGLE)+('CX','CZ','SWAP','CCX','CCZ'))
                    k=1 if op in SINGLE else 3 if op in ('CCX','CCZ') else 2
                    gates.append((op,*rng.sample(range(n),k)))
                a=dense(n,gates)
                for cls in (ExactFrameSimulator,FactoredFrameSimulator):
                    s=cls(n,max_support=1<<n,max_total_support=max(1<<n,n) if cls is FactoredFrameSimulator else None).run(gates) if cls is FactoredFrameSimulator else cls(n,max_support=1<<n).run(gates)
                    self.assertEqual(s.norm_squared(),CONE)
                    probs=[s.basis_probability(i) for i in range(1<<n)]
                    self.assertEqual(sum(probs,CZERO),CONE)
                    self.assertLess(max(abs(complex(p).real-abs(v)**2) for p,v in zip(probs,a)),2e-12)
                    for _ in range(14):
                        x,z=rng.randrange(1<<n),rng.randrange(1<<n)
                        self.assertLess(abs(complex(s.pauli_expectation(x,z))-dense_expect(a,x,z)),2e-12)

    def test_frame_factor_differential_exact(self):
        rng=Random(119);n=6
        for _ in range(8):
            gates=[]
            for _ in range(30):
                op=rng.choice(tuple(SINGLE)+('CX','CZ','SWAP','CCX','CCZ'))
                k=1 if op in SINGLE else 3 if op in ('CCX','CCZ') else 2
                gates.append((op,*rng.sample(range(n),k)))
            a=ExactFrameSimulator(n,max_support=1<<n).run(gates)
            b=FactoredFrameSimulator(n,max_support=1<<n,max_total_support=128).run(gates)
            self.assertEqual([a.basis_probability(i) for i in range(1<<n)],[b.basis_probability(i) for i in range(1<<n)])
            for j in range(20):
                x,z=rng.randrange(1<<n),rng.randrange(1<<n)
                self.assertEqual(a.pauli_expectation(x,z),b.pauli_expectation(x,z))

    def test_large_structures_and_factor_budget(self):
        ghz=[('H',0)]+[('CX',0,q) for q in range(1,64)]
        s=ExactFrameSimulator(64,max_support=2).run(ghz)
        self.assertEqual(s.support,1)
        self.assertEqual(s.basis_probability(0),Cyclo((1,0,0,0),1))
        self.assertEqual(s.basis_probability((1<<64)-1),Cyclo((1,0,0,0),1))
        self.assertEqual(s.basis_probability(1),CZERO)
        self.assertEqual(s.pauli_expectation((1<<64)-1,0),CONE)
        self.assertTrue(all(i in (0,(1<<64)-1) for i in s.sample_z(40,seed=10)))
        magic=[g for q in range(64) for g in (('H',q),('T',q))]
        a=ExactFrameSimulator(64,max_support=16)
        with self.assertRaises(ValueError):a.run(magic)
        b=FactoredFrameSimulator(64,max_support=16,max_total_support=256).run(magic)
        self.assertEqual(b.metrics()['max_factor_support'],2);self.assertEqual(b.support,128)
        self.assertEqual(b.metrics()['cartesian_frame_support'],1<<64)
        self.assertEqual(b.basis_probability(0),Cyclo((1,0,0,0),64))
        self.assertEqual(b.pauli_expectation(1,0),Cyclo((0,1,0,-1),1))
        self.assertEqual(b.norm_squared(),CONE)
        # Entangling non-Clifford merges only affected factors, exact phase.
        b.gate('CCX',0,1,2)
        self.assertEqual(b.metrics()['factor_count'],62)
        self.assertEqual(b.metrics()['max_factor_support'],8)
        self.assertEqual(b.basis_probability(0),Cyclo((1,0,0,0),64))
        # Phase-sensitive expectation checked against small exact reference.
        c=ExactFrameSimulator(3).run([g for q in range(3) for g in (('H',q),('T',q))]).gate('CCX',0,1,2)
        for x,z in [(1,0),(3,2),(4,7),(7,3)]:self.assertEqual(b.pauli_expectation(x,z),c.pauli_expectation(x,z))

    def test_atomic_budget_rollbacks(self):
        for op in ('CCZ','CCX'):
            for cls in (ExactFrameSimulator,FactoredFrameSimulator):
                s=cls(3,max_support=2).run([('H',0),('H',1)]+([('H',2)] if op=='CCZ' else []))
                before=s.metrics();p=s.pauli_expectation(7,0);prob=s.basis_probability(0)
                with self.assertRaises(ValueError):s.gate(op,0,1,2)
                self.assertEqual(s.metrics(),before)
                self.assertEqual(s.pauli_expectation(7,0),p)
                self.assertEqual(s.basis_probability(0),prob)
        s=FactoredFrameSimulator(4,max_support=8,max_total_support=5).run([('H',0),('T',0),('H',1)])
        before=s.metrics()
        with self.assertRaises(ValueError):s.gate('T',1)
        self.assertEqual(s.metrics(),before)
        for bad in [('CX',0,0),('H',True),('T',9),('NO',0)]:
            with self.assertRaises(ValueError):s.gate(*bad)

    def test_sampling_statistical_weak_simulation(self):
        # H T H produces P(0)=(2+sqrt(2))/4. Exact projector query separate
        # from a finite-draw frequency check, with deterministic seeded RNG.
        for cls in (ExactFrameSimulator,FactoredFrameSimulator):
            s=cls(1).run([('H',0),('T',0),('H',0)])
            p=Cyclo((2,1,0,-1),2);self.assertEqual(s.basis_probability(0),p)
            observed=Counter(s.sample_z(2000,seed=31))[0]/2000
            self.assertLess(abs(observed-complex(p).real),.035)

    def test_pure_affine_readout_and_biased_factor_product(self):
        rng=Random(761)
        for n in (3,5,7):
            for _ in range(5):
                gates=[]
                for _ in range(50):
                    op=rng.choice(('H','S','SDG','X','Y','Z','CX','CZ','SWAP'))
                    gates.append((op,*rng.sample(range(n),1 if op in SINGLE else 2)))
                a=dense(n,gates)
                for cls in (ExactFrameSimulator,FactoredFrameSimulator):
                    s=cls(n,max_support=1,max_total_support=n).run(gates) if cls is FactoredFrameSimulator else cls(n,max_support=1).run(gates)
                    self.assertLess(max(abs(complex(s.basis_probability(i)).real-abs(v)**2) for i,v in enumerate(a)),2e-12)
                    self.assertTrue(all(abs(a[i])>1e-10 for i in s.sample_z(100,seed=12)))
        # Permuted products: biased local measurements, exact joint
        # probability and finite draw marginal checks independent of dense.
        n=4;gates=[g for q in range(n) for g in [('H',q),('T',q),('H',q)]]+[('SWAP',0,3),('X',1)]
        a=dense(n,gates);s=FactoredFrameSimulator(n,max_support=2,max_total_support=8).run(gates)
        self.assertLess(max(abs(complex(s.basis_probability(i)).real-abs(v)**2) for i,v in enumerate(a)),2e-12)
        counts=Counter(s.sample_z(2048,seed=77))
        for q in range(n):
            exact=sum(abs(v)**2 for i,v in enumerate(a) if i>>q&1)
            empirical=sum(v for i,v in counts.items() if i>>q&1)/2048
            self.assertLess(abs(empirical-exact),.04)

    def test_cli_and_invalid_query(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'input.json';o=Path(d)/'output.json'
            spec={'n':3,'backend':'factored','circuit':[['H',0],['T',0],['CX',0,2]],
                  'queries':{'basis_probabilities':[0,'0x5',1],'paulis':[[[0,'Z'],[2,'Z']]],'samples':32,'seed':2}}
            p.write_text(json.dumps(spec))
            subprocess.run([sys.executable,'-m','axiom_gtc.exact_frame_simulator',str(p),'--output',str(o)],check=True)
            result=json.loads(o.read_text())
            self.assertEqual(result['basis_probabilities'][0]['value'],Cyclo((1,0,0,0),1).json())
            self.assertEqual(result['basis_probabilities'][1]['value'],Cyclo((1,0,0,0),1).json())
            self.assertEqual(result['basis_probabilities'][2]['value'],CZERO.json())
            self.assertEqual(result['pauli_expectations'][0]['value'],CONE.json())
            self.assertTrue(all(v in (0,5) for v in result['samples']))
            spec['queries']={'amplitudes':[0]}
            p.write_text(json.dumps(spec));o.unlink()
            result=subprocess.run([sys.executable,'-m','axiom_gtc.exact_frame_simulator',str(p),'--output',str(o)],capture_output=True)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(o.exists())

if __name__=='__main__':unittest.main()
