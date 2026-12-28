"""Receipt integrity and deterministic fixture tests (no timed assertions)."""
import importlib.util,json,statistics,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'docs/evidence/independent-kernel-r26/results.json'
MODULE=ROOT/'benchmarks/independent_r26/benchmark_csr_chain.py'
spec=importlib.util.spec_from_file_location('r26_csr_bench',MODULE);bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)

class IndependentCSRBenchTests(unittest.TestCase):
    def test_receipt_complete_exact_and_threads(self):
        r=json.loads(EVIDENCE.read_text());self.assertEqual(len(r['fixtures']),7);self.assertEqual(len(r['results']),84)
        seen=set();num=0
        for f in r['fixtures']:
            self.assertLessEqual(max(f['max_abs_partial_bound']),2**53)
        for item in r['results']:
            key=(item['case'],item['method'],item['round']);self.assertNotIn(key,seen);seen.add(key)
            self.assertEqual(item['max_abs_error'],0);self.assertEqual(item['num_mismatches'],0)
            self.assertEqual(len(item['warm_samples_ns']),60);self.assertTrue(all(x>0 for x in item['warm_samples_ns']))
            self.assertEqual(item['warm_median_ns'],statistics.median(item['warm_samples_ns']))
            self.assertEqual(item['affinity'],[5]);self.assertTrue(all(t['num_threads']==1 for t in item['threads']))
            num+=item['verified_calls']
        self.assertEqual(seen,{(c[0],m,k) for c in bench.CASES for m in bench.METHODS for k in range(2)})
        self.assertEqual(num,5460)
    def test_negative_controls(self):
        r=json.loads(EVIDENCE.read_text());overflow,fp,bound=r['negative_controls']
        self.assertEqual(overflow['gtc']['status'],'rejected');self.assertEqual(overflow['numpy_i64'],'0');self.assertEqual(overflow['scipy_i64'],'0')
        self.assertEqual(fp['gtc']['value'],2**53+1);self.assertNotEqual(fp['float64_result'],fp['expected']);self.assertFalse(fp['float64_admitted'])
        self.assertTrue(bound['float64_admitted']);self.assertEqual(bound['gtc']['value'],2**53-1)
    def test_deterministic_fixture(self):
        try:import numpy as np
        except ImportError:self.skipTest('NumPy benchmark dependency unavailable')
        with tempfile.TemporaryDirectory() as td:
            a=Path(td)/'a.npz';b=Path(td)/'b.npz';ra=bench.make_fixture(bench.CASES[0],a);rb=bench.make_fixture(bench.CASES[0],b)
            self.assertEqual(ra['expected_sha256'],rb['expected_sha256']);self.assertEqual(ra['stage_nnz'],rb['stage_nnz']);self.assertEqual(ra['fixture_sha256'],rb['fixture_sha256'])
            with np.load(a,allow_pickle=False) as d:
                self.assertEqual(d['expected'].shape,(4,64,1))
                self.assertLessEqual(int(np.max(np.abs(d['expected']))),max(ra['max_abs_partial_bound']))

if __name__=='__main__':unittest.main()
