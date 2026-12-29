"""Regression for opt-in runtime masks and the exact low-weight fallback."""
import sys,unittest
from pathlib import Path
from random import Random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_r39plus_lowweight import check,forced_gap
from benchmark_r39plus_runtime_root import small,large

class RuntimeRootTest(unittest.TestCase):
    def test_word_fallback_and_forced_zero_pivots(self):
        rng=Random(39004575)
        for w in (0,1,7,17,18,35):
            e={} if w==0 else forced_gap(w,w,rng)
            row=check(e)
            self.assertEqual(row['tail'],'exact')
            self.assertEqual(row['first_gap'],w)
            self.assertEqual(row['degree'],row['laurent_degree'])
            self.assertEqual(row['degree'],w)

    def test_every_correctable_small_syndrome_with_runtime_masks(self):
        a=small(4,39004558)
        self.assertEqual((a['lanes'],a['errors']),(1079,0))

    def test_full_field_padded_root_runtime_masks(self):
        a=large(39004568)
        self.assertEqual((a['lanes'],a['errors'],a['width']),(576,0,887))

if __name__=='__main__':unittest.main()
