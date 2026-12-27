import unittest
from random import Random
from axiom_gtc.exact_batch_readout import BatchFrameSimulator, simulate_json
from axiom_gtc.exact_frame_simulator import ExactFrameSimulator, Cyclo, CZERO, CONE


class ExactBatchTests(unittest.TestCase):
    def test_complete_mixed_circuit_distributions(self):
        for seed in range(60):
            rng=Random(seed);n=4;g=[]
            for _ in range(45):
                op=rng.choice(['H','S','SDG','X','Y','Z','T','TDG','CX','CZ','SWAP','CCX','CCZ'])
                k=3 if op.startswith('CC') else 2 if op in ('CX','CZ','SWAP') else 1
                g.append([op,*rng.sample(range(n),k)])
            a=ExactFrameSimulator(n).run(g);b=BatchFrameSimulator(n).run(g)
            indices=list(range(1<<n))
            exact=b.basis_probabilities(indices)
            self.assertEqual(exact,[a.basis_probability(i) for i in indices],seed)
            self.assertEqual(sum(exact,CZERO),CONE)
            self.assertTrue(all(v.real_sign()>=0 for v in exact))
            self.assertEqual(b.readout_metrics()['stored_terms'],b.support)

    def test_negative_phase_and_cancellation(self):
        s=BatchFrameSimulator(2).run([['H',0],['H',1],['CZ',0,1],['T',0],['H',0],['H',1]])
        a=ExactFrameSimulator(2).run([['H',0],['H',1],['CZ',0,1],['T',0],['H',0],['H',1]])
        self.assertEqual(s.basis_probabilities([0,2,2,3,1]),[a.basis_probability(i) for i in (0,2,2,3,1)])
        q=BatchFrameSimulator(1).run([['H',0],['T',0],['H',0]])
        self.assertEqual(q.basis_probabilities([0,1]),[Cyclo((2,1,0,-1),2),Cyclo((2,-1,0,1),2)])

    def test_large_ghz_chart(self):
        n=128;s=BatchFrameSimulator(n).run([['H',0]]+[['CX',0,i] for i in range(1,n)]+[['T',0]])
        self.assertEqual(s.basis_probabilities([0,1,(1<<n)-1]),[Cyclo((1,0,0,0),1),CZERO,Cyclo((1,0,0,0),1)])
        self.assertEqual(s.readout_metrics()['translation_rank'],1)
        self.assertLessEqual(s.readout_metrics()['stored_terms'],2)

    def test_cache_invalidation_and_budget_atomic(self):
        s=BatchFrameSimulator(3,max_support=1).run([['H',0]])
        before=s.basis_probabilities([0,1,2]);chart=s._chart
        for g in [('T',0),('CCZ',0,1,2)]:
            # CCZ needs all three active; on the current state it is identity.
            if g[0]=='T':
                with self.assertRaises(ValueError):s.gate(*g)
                self.assertEqual(s.basis_probabilities([0,1,2]),before);self.assertIs(s._chart,chart)
        s.gate('H',0)
        self.assertEqual(s.basis_probabilities([0,1,2]),[CONE,CZERO,CZERO])
        self.assertIsNot(s._chart,chart)
        with self.assertRaises(ValueError):s.basis_probabilities([0,8])
        with self.assertRaises(ValueError):s.basis_probabilities([0]*4097)
        with self.assertRaises(ValueError):s.basis_probabilities([True])

    def test_cli_and_refuse_amplitudes(self):
        spec={'n':2,'backend':'batch','gates':[['H',0],['CX',0,1],['RZ8',1,3]],'queries':{'basis_probabilities':[0,'0x3',2],'paulis':[[[0,'Z'],[1,'Z']]],'samples':8,'seed':2}}
        result=simulate_json(spec)
        self.assertEqual([x['value'] for x in result['basis_probabilities']],[Cyclo((1,0,0,0),1).json()]*2+[CZERO.json()])
        self.assertEqual(result['pauli_expectations'][0]['value'],CONE.json())
        self.assertTrue(set(result['samples'])<={0,3})
        spec['queries']={'amplitudes':[0]}
        with self.assertRaises(ValueError):simulate_json(spec)
