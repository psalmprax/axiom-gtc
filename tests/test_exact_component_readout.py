"""Independent small dense distributions, exact fallback and component caps."""
import json
from random import Random
from collections import Counter
import unittest
from axiom_gtc.exact_frame_simulator import ExactFrameSimulator,FactoredFrameSimulator,Cyclo,CONE,CZERO
from axiom_gtc.exact_component_readout import ComponentFrameSimulator,simulate_json
from test_exact_frame_simulator import dense,SINGLE,dense_expect

class TestExactComponents(unittest.TestCase):
    def test_exact_random_distribution_and_fallback(self):
        rng=Random(1707)
        for n in (3,4,5):
            for _ in range(8):
                gates=[]
                for _ in range(34):
                    op=rng.choice(tuple(SINGLE)+('CX','CZ','SWAP','CCX','CCZ'))
                    k=1 if op in SINGLE else 3 if op in ('CCX','CCZ') else 2
                    gates.append((op,*rng.sample(range(n),k)))
                d=dense(n,gates)
                a=ExactFrameSimulator(n,max_support=1<<n).run(gates)
                for cap in (1,8):
                    s=ComponentFrameSimulator(n,max_support=1<<n,max_total_support=64,max_readout_component=cap).run(gates)
                    p=[s.basis_probability(i) for i in range(1<<n)]
                    self.assertEqual(p,[a.basis_probability(i) for i in range(1<<n)])
                    self.assertEqual(sum(p,CZERO),CONE)
                    self.assertLess(max(abs(complex(x).real-abs(y)**2) for x,y in zip(p,d)),2e-12)
                    for i in range(6):
                        x,z=rng.randrange(1<<n),rng.randrange(1<<n)
                        self.assertEqual(s.pauli_expectation(x,z),a.pauli_expectation(x,z))

    def test_phase_bell128_and_table_cache(self):
        n=128;h=n//2
        g=[gate for q in range(h) for gate in [('H',q),('T',q),('CX',q,q+h)]]
        s=ComponentFrameSimulator(n,max_support=16,max_total_support=2*n+16).run(g)
        r=s.readout_metrics()
        self.assertEqual(r,{'component_count':64,'max_measurement_component':2,'admission':True,'predicted_table_entries':256})
        self.assertEqual(s.basis_probability(0),Cyclo((1,0,0,0),64))
        self.assertEqual(s.basis_probability((1<<n)-1),Cyclo((1,0,0,0),64))
        self.assertEqual(s.basis_probability(1),CZERO)
        self.assertEqual(s.pauli_expectation((1<<0)|(1<<h),0),Cyclo((0,1,0,-1),1))
        self.assertTrue(all(v>>h==v&((1<<h)-1) for v in s.sample_z(1000,seed=93)))
        table=s.component_tables();self.assertIs(table,s.component_tables())
        self.assertEqual(len(table),64)
        self.assertTrue(all(sum(p,CZERO)==CONE for _,p in table))
        s.gate('X',0)
        self.assertIsNot(s.component_tables(),table)
        self.assertEqual(s.basis_probability(0),CZERO)
        self.assertEqual(s.basis_probability(1),Cyclo((1,0,0,0),64))
        self.assertTrue(all((v^1)>>h==(v^1)&((1<<h)-1) for v in s.sample_z(100,seed=94)))

    def test_cap_fallback_and_weighted_samples(self):
        g=[('H',0),('T',0),('H',0),('CX',0,2),('H',1),('T',1),('H',1),('CX',1,3)]
        a=FactoredFrameSimulator(4).run(g)
        for limits in ({'max_readout_component':1},{'max_readout_table':4}):
            s=ComponentFrameSimulator(4,**limits).run(g)
            self.assertIsNone(s.component_tables())
            self.assertFalse(s.readout_metrics()['admission'])
            self.assertEqual([s.basis_probability(i) for i in range(16)],[a.basis_probability(i) for i in range(16)])
            self.assertTrue(all(v in (0,5,10,15) for v in s.sample_z(64,seed=9)))
        s=ComponentFrameSimulator(4).run(g)
        hist=Counter(s.sample_z(2048,seed=93))
        self.assertTrue(set(hist)<=set((0,5,10,15)))
        p0=(2+2**.5)/4
        self.assertLess(abs(sum(c for k,c in hist.items() if not k&1)/2048-p0),.04)

    def test_cli_component_queries(self):
        spec={'n':3,'backend':'components','circuit':[['H',0],['T',0],['CX',0,2]],
            'queries':{'basis_probabilities':[0,1,5],'paulis':[[[0,'Z'],[2,'Z']]],'samples':32,'seed':2}}
        r=simulate_json(spec)
        self.assertEqual(r['basis_probabilities'][0]['value'],Cyclo((1,0,0,0),1).json())
        self.assertEqual(r['basis_probabilities'][1]['value'],CZERO.json())
        self.assertEqual(r['basis_probabilities'][2]['value'],Cyclo((1,0,0,0),1).json())
        self.assertEqual(r['pauli_expectations'][0]['value'],CONE.json())
        self.assertTrue(all(v in (0,5) for v in r['samples']))
        self.assertRaises(ValueError,simulate_json,{**spec,'queries':{'amplitudes':[0]}})

if __name__=='__main__':unittest.main()
