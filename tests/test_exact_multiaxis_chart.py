import unittest
from random import Random
from axiom_gtc.exact_batch_readout import BatchFrameSimulator
from axiom_gtc.exact_dormant_chart import DormantChartSimulator,_inverse_reframe
from axiom_gtc.exact_multiaxis_chart import MultiaxisChartSimulator
from axiom_gtc.exact_frame_simulator import Pauli,Cyclo,CONE,CZERO
from axiom_gtc.exact_multiaxis_cli import simulate_json


class TestMultiaxis(unittest.TestCase):
    def test_controlled_basis_action(self):
        # Independent permutation/phase evaluation of V† P V on every
        # computational input word, not Pauli-multiplication identity alone.
        rng=Random(51937)
        for _ in range(160):
            q=rng.randrange(3);axis=1<<q
            x=rng.randrange(8)&~axis;z=rng.randrange(8)&~axis
            a=Pauli(x,z,(x&z).bit_count()+2*rng.randrange(2))
            v=Pauli(rng.randrange(8),rng.randrange(8),rng.randrange(4))
            phase,sign=rng.randrange(2),rng.randrange(2)
            result=_inverse_reframe(v,axis,a,phase,sign)
            for w in range(8):
                b=w;p=0
                if b&axis:p+=a.phase_on(b);b^=a.x;p+=phase+2*sign
                p+=v.phase_on(b);b^=v.x
                if b&axis:p-=phase+2*sign;p+=a.phase_on(b);b^=a.x
                self.assertEqual((b,p&3),(w^result.x,result.phase_on(w)))

    def test_mixed_exact_full_distributions(self):
        for seed in range(60):
            rng=Random(seed+98921);g=[]
            for _ in range(40):
                op=rng.choice(['H','S','SDG','X','Y','Z','T','TDG','CX','CZ','SWAP','CCX','CCZ'])
                k=3 if op.startswith('CC') else 2 if op in ('CX','CZ','SWAP') else 1
                g.append([op,*rng.sample(range(4),k)])
            a=BatchFrameSimulator(4).run(g);x=list(range(16));p=a.basis_probabilities(x)
            for cls in (DormantChartSimulator,MultiaxisChartSimulator):
                s=cls(4).run(g);self.assertEqual(s.basis_probabilities(x),p)
                for _ in range(8):
                    i,j=rng.randrange(16),rng.randrange(16)
                    self.assertEqual(s.pauli_expectation(i,j),a.pauli_expectation(i,j))
                self.assertEqual(sum(p,CZERO),CONE)
                self.assertTrue(all(p[y].real_sign()>0 for y in s.sample_z(32,seed=seed)))

    def test_dormant_atomic_rejection(self):
        s=DormantChartSimulator(2,max_support=1).run([['H',0],['H',1],['CX',0,1]])
        before=s.metrics();cert=s.chart_certificates();rows=(s._x[:],s._z[:]);p=s.basis_probabilities([0,1,2,3])
        with self.assertRaises(ValueError):s.gate('T',1)
        self.assertEqual(s.metrics(),before);self.assertEqual(s.chart_certificates(),cert)
        self.assertEqual((s._x,s._z),rows);self.assertEqual(s.basis_probabilities([0,1,2,3]),p)

    def test_hidden_rotation_large(self):
        n=64;rng=Random(98435);g=[['H',i] for i in range(n)]+[['S',i] for i in range(0,n,3)]
        g += [['CX',*rng.sample(range(n),2)] for _ in range(n*8)]
        g += [['T' if i%2 else 'TDG',i] for i in range(n)]
        s=MultiaxisChartSimulator(n,max_support=32,max_total_support=256).run(g)
        self.assertEqual(s.basis_probabilities([0,(1<<n)-1,7]),[Cyclo((1,0,0,0),n)]*3)
        self.assertEqual(s.metrics()['active_support'],2*n);self.assertEqual(s.metrics()['factor_merges'],0)
        self.assertEqual(s.localization_metrics()['localized_rank'],n)
        self.assertTrue(s.chart_certificates())
        self.assertEqual(s.norm_squared(),CONE)

    def test_hidden_readout_analytic_and_cache(self):
        n=12;rng=Random(11681);network=[['CX',*rng.sample(range(n),2)] for _ in range(n*8)]
        g=[v for q in range(n) for v in [['H',q],['T',q],['H',q]]]+network
        s=MultiaxisChartSimulator(n,max_support=32,max_total_support=128).run(g)
        q=[0,(1<<n)-1]+[rng.getrandbits(n) for _ in range(32)]
        p0=Cyclo((2,1,0,-1),2);p1=Cyclo((2,-1,0,1),2)
        def expect(y):
            for _,c,t in reversed(network):
                if y>>c&1:y^=1<<t
            v=CONE
            for i in range(n):v=v*(p1 if y>>i&1 else p0)
            return v
        self.assertEqual(s.basis_probabilities(q),[expect(y) for y in q])
        self.assertEqual(s.localization_metrics()['localized_rank'],n)
        cert=s.localization_certificate();self.assertEqual(sum(len(x['measurement_combinations']) for x in cert),n)
        for factor in cert:
            for comb,c in zip(factor['measurement_combinations'],factor['localized_paulis']):
                p=s.inverse_pauli(0,comb);self.assertEqual([p.x,p.z,p.p],c)
                self.assertEqual((p.x|p.z)&~factor['factor_mask'],0)
        self.assertEqual(len(s.sample_z(128,seed=3)),128)
        s.gate('X',0)
        self.assertEqual(s.basis_probabilities(q),[expect(y^1) for y in q])
        self.assertNotEqual(s.localization_certificate(),cert)

    def test_incomplete_and_cap_fallback(self):
        g=[['H',0],['T',0],['H',0],['H',1],['T',1],['H',1],['CX',0,1],['H',0]]
        a=BatchFrameSimulator(2).run(g);p=a.basis_probabilities(list(range(4)))
        for limit in (1,65536):
            s=MultiaxisChartSimulator(2,max_localization_rows=limit).run(g)
            self.assertEqual(s.basis_probabilities(list(range(4))),p)
            self.assertFalse(s.localization_metrics()['admission'])
            self.assertIsNone(s.localization_certificate())
            self.assertTrue(all(p[x].real_sign()>0 for x in s.sample_z(64,seed=7)))
        s=MultiaxisChartSimulator(2,max_localized_sample_entries=1).run([['H',0],['T',0],['H',0],['H',1],['T',1],['H',1]])
        self.assertEqual(len(s.sample_z(32,seed=2)),32)

    def test_cli_and_invalid_query(self):
        spec={'n':3,'backend':'multiaxis','gates':[['H',0],['H',1],['H',2],['CX',0,1],['CX',1,2],['T',1]],
              'queries':{'basis_probabilities':[0,'0x7'],'paulis':[[[0,'Z']]],'samples':8,'seed':2}}
        result=simulate_json(spec)
        self.assertEqual([x['value'] for x in result['basis_probabilities']],[Cyclo((1,0,0,0),3).json()]*2)
        self.assertEqual(result['pauli_expectations'][0]['value'],CZERO.json())
        self.assertEqual(len(result['samples']),8)
        spec['queries']={'amplitudes':[0]}
        with self.assertRaises(ValueError):simulate_json(spec)
