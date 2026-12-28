"""Validate complete matched R27 evidence; timing is not a unit-test gate."""
import collections,json,statistics,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'docs/evidence'
MAIN='independent-kernel-r27';FOLLOW='independent-kernel-r27-followup';REUSE='independent-kernel-r27-reuse'
def load(name):return json.loads((ROOT/name/'results.json').read_text())

class IndependentR27Receipts(unittest.TestCase):
    def test_exact_frozen_fixture_identity(self):
        previous=load('independent-kernel-r26')['fixtures'];now=load(MAIN)['fixtures'];self.assertEqual(len(now),11)
        for p,q in zip(previous,now):
            self.assertEqual(p['case'],q['case']);self.assertEqual(p['fixture_sha256'],q['fixture_sha256']);self.assertEqual(p['expected_sha256'],q['expected_sha256'])
    def test_complete_replays_and_accuracy(self):
        expected=[(MAIN,176,11440,8),(FOLLOW,96,6240,6),(REUSE,24,1560,4)]
        for name,count,calls,methods in expected:
            with self.subTest(name=name):
                d=load(name);rows=d['results'];self.assertEqual(len(rows),count);self.assertEqual(sum(r['verified_calls'] for r in rows),calls)
                self.assertEqual(len({(r['case'],r['method'],r['round']) for r in rows}),count)
                self.assertEqual(len({r['method'] for r in rows}),methods)
                self.assertEqual(max(r['max_abs_error'] for r in rows),0);self.assertEqual(sum(r['num_mismatches'] for r in rows),0)
                for r in rows:
                    self.assertEqual(r['affinity'],[5]);self.assertTrue(all(t['num_threads']==1 for t in r['threads']))
                    self.assertEqual(len(r['warm_samples_ns']),60);self.assertEqual(r['warm_median_ns'],statistics.median(r['warm_samples_ns']))
                for f in d['fixtures']:self.assertLessEqual(max(f['max_abs_partial_bound']),2**53)
    def test_negative_controls_preserved(self):
        for name in (MAIN,FOLLOW,REUSE):
            a,b,c=load(name)['negative_controls'];self.assertEqual(a['gtc']['status'],'rejected');self.assertEqual(a['scipy_i64'],'0');self.assertEqual(a['numpy_i64'],'0')
            self.assertEqual(b['gtc']['value'],2**53+1);self.assertFalse(b['float64_admitted']);self.assertNotEqual(b['expected'],b['float64_result'])
            self.assertTrue(c['float64_admitted']);self.assertEqual(c['gtc']['value'],2**53-1)

if __name__=='__main__':unittest.main()
