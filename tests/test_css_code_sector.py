import json
from pathlib import Path
import random
import unittest
import sys
import numpy as np
from axiom_gtc.css_code_sector import CSSCode,CSSCodeSector,LowWeightCSSDecoder,CYCLIC64_X,CYCLIC64_Z,parity


class CSSCodeTests(unittest.TestCase):
    def test_generic_dense_physical_amplitudes_and_signed_logical(self):
        code=CSSCode(4,(3,),(3,8),4,4)
        state=np.array([.6,.8j]);q=CSSCodeSector(code,state)
        ref=np.zeros(16,complex)
        for branch in (0,1):
            for i in (0,3):ref[i^(4 if branch else 0)]=state[branch]/np.sqrt(2)
        for x,z in [(3,6),(4,7),(8,9),(15,15),(1,3)]:
            q.pauli(x,z);v=np.zeros(16,complex)
            for i,a in enumerate(ref):v[i^x]=a*(-1 if parity(i,z) else 1)
            ref=v
            np.testing.assert_allclose([q.amplitude(i) for i in range(16)],ref,atol=1e-12)
            np.testing.assert_allclose([q.materialize().get(i,0) for i in range(16)],ref,atol=1e-12)
        q=CSSCodeSector(code,state);q.pauli(4,4);before=[q.amplitude(i) for i in range(16)];q.canonicalize()
        np.testing.assert_allclose([q.amplitude(i) for i in range(16)],before,atol=1e-12)

    def test_cyclic_geometry_and_budget(self):
        c=CSSCode.cyclic64();self.assertEqual((len(c.sx),len(c.sz)),(19,44));self.assertEqual(c.sz[-1],1<<63);self.assertEqual(c.basis_support,524288)
        q=CSSCodeSector(c,(.6,.8j));self.assertEqual(q.support,1048576)
        for cap in (1000000,1048576,0,True):
            with self.assertRaises(ValueError):q.materialize(max_support=cap)
        with self.assertRaises(ValueError):q.materialize_sparse_basis(0,max_support=524287)
        self.assertEqual(q.amplitude(1<<63),0j)
        self.assertNotEqual(q.amplitude(c.lx),0j)

    def test_cyclic_syndrome_equivalence_and_recovery(self):
        c=CSSCode.cyclic64();d=LowWeightCSSDecoder(c);state=np.array([.6,.8j]);rng=random.Random(261226)
        self.assertEqual(d.table_sizes,(43745,41728))
        for weight in range(4):
            for _ in range(12):
                x=z=0
                for i in rng.sample(range(64),weight):
                    e=rng.randrange(1,4);x|=(e&1)<<i;z|=((e>>1)&1)<<i
                q=CSSCodeSector(c,state).pauli(x,z)
                expect=(sum(parity(x,r)<<i for i,r in enumerate(c.sz)),sum(parity(z,r)<<i for i,r in enumerate(c.sx)))
                self.assertEqual(q.syndrome(),expect);rep=d.representative(expect);self.assertIsNotNone(rep)
                self.assertEqual(q.correct(d),expect)
                np.testing.assert_allclose(q.state,state*(-1 if parity(rep[1],x) else 1),atol=1e-12)
        q=CSSCodeSector(c,state).pauli(1<<63,1<<63);self.assertIsNotNone(q.correct(d));np.testing.assert_allclose(q.state,state)
        for x,z in [(c.lx,0),(0,c.lz),(c.lx,c.lz)]:
            q=CSSCodeSector(c,state).pauli(x,z);self.assertEqual(q.syndrome(),(0,0));q.correct(d)
            expect=state.copy()
            if z:expect[1]*=-1
            if x:expect=expect[::-1]
            np.testing.assert_allclose(q.state,expect,atol=1e-12)
            self.assertFalse(np.allclose(q.state,state))

    def test_higher_weight_and_decoder_abstention(self):
        c=CSSCode.cyclic64();d=LowWeightCSSDecoder(c);rng=random.Random(451);abstentions=0
        for w in range(4,9):
            for _ in range(12):
                x=sum(1<<q for q in rng.sample(range(63),w));q=CSSCodeSector(c,(.6,.8j)).pauli(x)
                original=(q.x,q.z,q.sign,q.state.copy());expected=sum(parity(x,r)<<i for i,r in enumerate(c.sz));self.assertEqual(q.syndrome(),(expected,0))
                if q.correct(d) is None:
                    abstentions+=1;self.assertEqual((q.x,q.z,q.sign),original[:3]);np.testing.assert_array_equal(q.state,original[3])
                    with self.assertRaises(ValueError):q.logical(np.eye(2))
        self.assertGreater(abstentions,0)
        # Single-logical repetition-X code has ambiguous Z logical classes at radius 1.
        tiny=CSSCode(2,(),(3,),3,1);dec=LowWeightCSSDecoder(tiny,radius=1);q=CSSCodeSector(tiny).pauli(z=1)
        self.assertIsNone(q.correct(dec));self.assertEqual(q.z,1)

    def test_retained_receipt_and_source_hashes(self):
        root=Path(__file__).resolve().parents[1]
        r=json.loads((root/'benchmarks/qec64-cyclic-css-sector-receipt.json').read_text())
        sys.path.insert(0, str(root/'benchmarks'))
        from historical_provenance import verify_historical_receipt, verify_historical_sources
        # The receipt's source_GTC_commit is its predecessor, not the commit containing measured source.
        commit='dc11ada12d7798e27bcbcd817ee48a290a9ca851'
        tree='6443a046f0e8a69510e32444e91276f6d3c4260d'
        verify_historical_receipt(root,commit,'benchmarks/qec64-cyclic-css-sector-receipt.json')
        verify_historical_sources(root,commit,tree,r['source_sha256'])
        q=r['query_panel'];self.assertEqual((q['cases_per_trial'],q['queries_per_trial'],len(q['trials'])),(96,12288,3));self.assertLess(q['max_absolute_amplitude_error'],1e-12)
        s=r['sparse_basis'];self.assertEqual(s['signed_entries_matched'],524288);self.assertEqual(s['exact_probability_mass'],'1');self.assertTrue(s['combined_above_cap_refused'])
        a=r['recovery'];self.assertEqual(a['correctable_cases'],80);self.assertEqual(a['higher_weight_cases'],a['higher_weight_abstentions']+a['higher_weight_accepted_correct_coset']+a['higher_weight_accepted_residual_logical']);self.assertEqual(a['zero_syndrome_logical_controls'],3)

    def test_invalid_code_and_mask(self):
        for args in [(3,(1,),(1,),2,2),(3,(1,1),(),2,2),(3,(1,),(2,),4,1),(3,(1,),(2,),True,4),(64,CYCLIC64_X,CYCLIC64_Z[:-1],1,1)]:
            with self.assertRaises(ValueError):CSSCode(*args)
        q=CSSCodeSector(CSSCode.cyclic64())
        for x in (-1,1<<64,True):
            with self.assertRaises(ValueError):q.pauli(x)
            with self.assertRaises(ValueError):q.amplitude(x)
        with self.assertRaises(ValueError):q.logical(np.zeros((2,2)))
        with self.assertRaises(ValueError):LowWeightCSSDecoder(q.code,max_patterns=1)


if __name__=='__main__':unittest.main()
