import hashlib
import json
from pathlib import Path
import random
import unittest
import numpy as np
from axiom_gtc.css_code_sector import CSSCodeSector,LowWeightCSSDecoder
from axiom_gtc.root_css64 import RootCSS64Batch,root64_code,root64_sector,MAX_BATCH_QUERIES

ROOT=Path(__file__).resolve().parents[1]

class RootCSS64BatchTests(unittest.TestCase):
    def test_exact_geometry_and_budget(self):
        c=root64_code();self.assertEqual((c.n,len(c.sx),len(c.sz),c.sz[-1]),(64,23,40,1<<63));self.assertEqual(c.basis_support,8_388_608)
        q=root64_sector((.6,.8j));self.assertEqual(q.support,16_777_216)
        for f in (lambda:q.materialize_sparse_basis(0),lambda:q.materialize_sparse_basis(1),lambda:q.materialize(),lambda:q.materialize(max_support=16_777_216)):
            with self.assertRaises(ValueError):f()
        self.assertEqual(root64_sector().support,8_388_608)
        with self.assertRaises(ValueError):root64_sector().materialize()

    def test_seeded_batch_vs_scalar_exact_phase_and_syndrome(self):
        batch=RootCSS64Batch();c=batch.code;rng=random.Random(606);x=[];z=[];signs=[];states=[];queries=[];syn=[];answers=[]
        for i in range(48):
            a=rng.getrandbits(64);b=rng.getrandbits(64);v=np.array([rng.random()+1j*rng.random(),rng.random()+1j*rng.random()],complex);v/=np.linalg.norm(v)
            q=CSSCodeSector(c,v).pauli(a,b);q.sign=-1 if i%2 else 1
            x.append(a);z.append(b);signs.append(q.sign);states.append(v);syn.append(q.syndrome());indices=[]
            for k in range(96):
                j=c.lx if k%2 else 0
                for g in c.sx:
                    if rng.randrange(2):j^=g
                if k%3==0:j^=1<<63
                indices.append(j^a)
            queries.append(indices);answers.append([q.amplitude(j) for j in indices])
        x,z=np.array(x,np.uint64),np.array(z,np.uint64)
        np.testing.assert_array_equal(batch.syndrome_pairs(x,z),np.array(syn,np.uint64))
        np.testing.assert_array_equal(batch.amplitude_queries(x,z,np.array(signs,np.int8),np.array(states,np.complex128),np.array(queries,np.uint64)),np.array(answers,np.complex128))

    def test_independent_support_membership_and_logical_witness(self):
        c=root64_code();a=np.array([.6,.8j]);q=root64_sector(a);d=LowWeightCSSDecoder(c)
        # Sample algebraic support without attempting 8,388,608-entry materialization.
        rng=random.Random(451)
        for j in range(128):
            word=c.lx if j%2 else 0
            for g in c.sx:
                if rng.randrange(2):word^=g
            self.assertTrue(all((word&z).bit_count()%2==0 for z in c.sz))
            self.assertEqual(q.amplitude(word),complex(a[j%2]*2**(-23/2)))
            self.assertEqual(q.amplitude(word^(1<<63)),0j)
        q.pauli(c.lx,c.lz);self.assertEqual(q.syndrome(),(0,0));q.correct(d)
        np.testing.assert_array_equal(q.state,np.array([-.8j,.6]))

    def test_batch_fails_closed(self):
        b=RootCSS64Batch();x=np.array([0],np.uint64);sign=np.array([1],np.int8);v=np.array([[1,0]],np.complex128);i=np.array([[0,1]],np.uint64)
        for args in ((x.astype(np.int64),x,sign,v,i),(x,x,sign.astype(np.int64),v,i),(x,x,np.array([0],np.int8),v,i),(x,x,sign,np.array([[1,1]],np.complex128),i),(x,x,sign,np.array([[complex('nan'),0]],np.complex128),i),(x,x,sign,v,i.astype(float)),(x,x,sign,v,np.empty((1,MAX_BATCH_QUERIES+1),np.uint64)),(x,x,sign,v,np.empty((2,0),np.uint64))):
            with self.assertRaises(ValueError):b.amplitude_queries(*args)
        with self.assertRaises(ValueError):b.syndrome_pairs(x,x.astype(np.int64))
        with self.assertRaises(ValueError):b.syndrome_pairs(x,np.array([],np.uint64))
        empty=np.empty((0,),np.uint64);self.assertEqual(b.syndrome_pairs(empty,empty).shape,(0,2))
        self.assertEqual(b.amplitude_queries(empty,empty,np.empty(0,np.int8),np.empty((0,2),np.complex128),np.empty((0,3),np.uint64)).shape,(0,3))

    def test_retained_receipt_and_source_hashes(self):
        r=json.loads((ROOT/'benchmarks/qec64-root-css-batch-receipt.json').read_text())
        for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),digest)
        self.assertEqual((r['single_branch_support'],r['combined_support'],r['materialization_refusals']),(8_388_608,16_777_216,4))
        self.assertEqual((r['matched_syndrome_pairs_per_trial'],r['matched_amplitude_queries_per_trial'],len(r['trials'])),(96,12288,3));self.assertLess(r['max_abs_error'],1e-12)
        d=r['decoder_validation'];self.assertEqual(d['higher_weight_cases'],d['higher_weight_abstentions']+d['higher_weight_admitted_correct_coset']+d['higher_weight_admitted_residual_logical'])

if __name__=='__main__':unittest.main()
