import unittest
from random import Random
from unittest.mock import patch
from axiom_gtc.exact_affine_sampling import AffineSampleFrameSimulator
from axiom_gtc.exact_component_readout import ComponentFrameSimulator
from axiom_gtc.exact_factored_batch_readout import FactoredBatchFrameSimulator
from axiom_gtc.exact_batch_readout import BatchFrameSimulator
from axiom_gtc.exact_frame_simulator import Cyclo,CZERO,CONE


class ReadoutExtensionsTests(unittest.TestCase):
    def test_exact_fiber_distributions(self):
        for seed in range(45):
            rng=Random(seed);g=[]
            for _ in range(45):
                op=rng.choice(['H','S','SDG','X','Y','Z','T','TDG','CX','CZ','SWAP','CCX','CCZ'])
                k=3 if op.startswith('CC') else 2 if op in ('CX','CZ','SWAP') else 1
                g.append([op,*rng.sample(range(4),k)])
            s=AffineSampleFrameSimulator(4).run(g);tables=[]
            original=ComponentFrameSimulator._distribution_sampler
            def capture(self,table):
                tables.append(table);return original(self,table)
            with patch.object(ComponentFrameSimulator,'_distribution_sampler',capture):
                nd,_,groups=s._prepare_sampler()
            values=[CZERO]*16
            for (syndrome,rows,free,_),table in zip(groups,tables[:-1]):
                for label,mass in enumerate(table):
                    words=[]
                    for v in range(16):
                        if v&~free:continue
                        rhs=syndrome|(label<<nd);word=v
                        for q,(m,c) in rows:
                            word|=(((c&rhs).bit_count()+(m&word).bit_count())&1)<<q
                        words.append(word)
                    for w in words:values[w]=values[w]+mass.dyadic(free.bit_count())
            self.assertEqual(values,s.basis_probabilities(list(range(16))),seed)
            self.assertEqual(sum(values,CZERO),CONE)
            self.assertTrue(all(values[w].real_sign()>0 for w in s.sample_z(64,seed=seed)))

    def test_affine_large_and_fallback(self):
        s=AffineSampleFrameSimulator(128).run([['H',0]]+[['CX',0,i] for i in range(1,128)]+[['T',0]])
        self.assertEqual(set(s.sample_z(128,seed=4)),{0,(1<<128)-1})
        self.assertEqual(s.sampling_metrics()['table_entries'],2)
        q=AffineSampleFrameSimulator(3,max_sample_entries=1).run([['H',0],['T',0],['H',0]])
        self.assertFalse(q.sampling_metrics()['admission'])
        self.assertTrue(set(q.sample_z(20,seed=32))<={0,1})

    def test_factor_charts_and_fallback(self):
        g=[['H',0],['T',0],['H',0],['CX',0,2],['H',1],['T',1],['H',1],['CX',1,3]]
        a=BatchFrameSimulator(4).run(g);x=list(range(16))
        for cap in (1,32):
            b=FactoredBatchFrameSimulator(4,max_chart_terms=cap).run(g)
            self.assertEqual(b.basis_probabilities(x),a.basis_probabilities(x))
            self.assertEqual(b.batch_readout_metrics()['admission'],cap==32)
            b.gate('X',0)
            self.assertEqual(b.basis_probabilities(x),a.basis_probabilities([i^1 for i in x]))
        c=FactoredBatchFrameSimulator(128).run([['H',i] for i in range(128)]+[['T',i] for i in range(128)])
        self.assertEqual(c.basis_probabilities([0,2**128-1]),[Cyclo((1,0,0,0),128)]*2)
        self.assertEqual(c.batch_readout_metrics()['stored_chart_terms'],256)
        self.assertEqual(c.batch_readout_metrics()['global_cartesian_terms'],1<<128)
