import unittest
try:import torch
except ImportError:torch=None
@unittest.skipIf(torch is None,'torch optional')
class CorpusTests(unittest.TestCase):
    def test_exact_coverage(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
        from standard_corpus import evaluate
        from types import SimpleNamespace
        import math
        class Uniform:
            def __call__(self,input_ids,use_cache=False):return SimpleNamespace(logits=torch.zeros(*input_ids.shape,7))
        for n in (2,7,17,64,65,123):
            r=evaluate(Uniform(),torch.arange(n).reshape(1,-1)%7,window=16,stride=7)
            self.assertEqual(r['evaluated_tokens'],n-1);self.assertAlmostEqual(r['perplexity'],7.,places=5)
