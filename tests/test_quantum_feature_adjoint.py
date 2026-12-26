import unittest
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures,context_features
from axiom_gtc.quantum_feature_adjoint import AdjointQuantumFeatures

class AdjointTests(unittest.TestCase):
    def test_exact_shift_equivalence(self):
        r=np.random.default_rng(409);ref=QuantumFeatures();q=AdjointQuantumFeatures()
        for n in (1,12,64):
            for _ in range(3):
                x=context_features(r.integers(27,size=(n,2)))
                t=r.normal(size=16);u=r.normal(size=(n,23))
                np.testing.assert_allclose(q.shift_gradient(x,t,u),ref.shift_gradient(x,t,u),rtol=1e-12,atol=2e-12)
        with self.assertRaises(ValueError):q.shift_gradient(x,t,np.ones((n,22)))

    def test_receipt_identity_and_nonpromotion(self):
        import json,hashlib
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        r=json.loads((root/'benchmarks/qtoken-adjoint-receipt.json').read_text())
        for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
        self.assertLess(r['gradient_max_error'],1e-12)
        self.assertLess(r['matched_checkpoint_max_error'],1e-10)
        m=r['matched_training'];self.assertAlmostEqual(m['parameter_shift']['test']['nll'],m['adjoint']['test']['nll'],places=12)
        orig=json.loads((root/'benchmarks/qtoken-alice-receipt.json').read_text())
        self.assertLess(orig['arms']['mlp']['extended']['test']['perplexity'],r['extended_quantum_192_updates']['test']['perplexity'])
