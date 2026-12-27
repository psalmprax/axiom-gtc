import unittest
from random import Random
from axiom_gtc.exact_batch_readout import BatchFrameSimulator
from axiom_gtc.exact_nonlinear_chart import NonlinearChartSimulator
from axiom_gtc.exact_frame_simulator import Cyclo,CONE,CZERO
from axiom_gtc.exact_multiaxis_cli import simulate_json


class TestNonlinearChart(unittest.TestCase):
    def test_interleaved_mixed_exact(self):
        for seed in range(80):
            r=Random(seed+778);n=4;g=[]
            for _ in range(40):
                op=r.choice(['H','S','SDG','X','Y','Z','T','TDG','CX','CZ','SWAP','CCX','CCZ'])
                k=3 if op.startswith('CC') else 2 if op in ('CX','CZ','SWAP') else 1
                g.append([op,*r.sample(range(n),k)])
            a=BatchFrameSimulator(n).run(g);b=NonlinearChartSimulator(n).run(g)
            self.assertEqual(a.basis_probabilities(list(range(16))),b.basis_probabilities(list(range(16))))
            for _ in range(8):
                x,z=r.randrange(16),r.randrange(16)
                self.assertEqual(a.pauli_expectation(x,z),b.pauli_expectation(x,z))

    def test_nonlinear_large_hidden_chart(self):
        n=48;r=Random(81+n)
        g=[['H',i] for i in range(n)]+[['CX',*r.sample(range(n),2)] for _ in range(n*8)]
        g += [['CCZ',i,i+1,i+2] for i in range(0,n,3)]
        s=NonlinearChartSimulator(n,max_support=16,max_total_support=512).run(g)
        self.assertEqual(s.metrics()['nonlinear_localized_generators'],n)
        self.assertEqual(s.metrics()['active_support'],128)
        self.assertEqual(s.metrics()['max_factor_support'],8)
        self.assertEqual(s.basis_probabilities([0,5,(1<<n)-1]),[Cyclo((1,0,0,0),n)]*3)
        self.assertEqual(s.pauli_expectation(1,0),Cyclo((1,0,0,0),1))
        self.assertEqual(s.pauli_expectation(1|8,0),Cyclo((1,0,0,0),2))
        self.assertEqual(s.norm_squared(),CONE)
        self.assertEqual(len(s.nonlinear_certificates()),n//3)

    def test_ccz_ccx_atomic_cap(self):
        for op in ('CCZ','CCX'):
            s=NonlinearChartSimulator(3,max_support=1).run([['H',0],['H',1]]+([['H',2]] if op=='CCZ' else []))
            old=s.metrics();rows=(s._x[:],s._z[:]);p=s.basis_probabilities(list(range(8)))
            with self.assertRaises(ValueError):s.gate(op,0,1,2)
            self.assertEqual(s.metrics(),old);self.assertEqual((s._x,s._z),rows)
            self.assertEqual(s.nonlinear_certificates(),[])
            self.assertEqual(s.basis_probabilities(list(range(8))),p)

    def test_cli(self):
        data={'n':3,'backend':'nonlinear','gates':[['H',0],['H',1],['H',2],['CX',0,1],['CX',1,2],['CCZ',0,1,2]],
            'queries':{'basis_probabilities':[0,7],'paulis':[[[0,'X']]],'samples':8,'seed':2}}
        result=simulate_json(data)
        self.assertEqual([x['value'] for x in result['basis_probabilities']],[Cyclo((1,0,0,0),3).json()]*2)
        self.assertEqual(result['pauli_expectations'][0]['value'],Cyclo((1,0,0,0),1).json())
        self.assertEqual(len(result['nonlinear_certificates']),1)
