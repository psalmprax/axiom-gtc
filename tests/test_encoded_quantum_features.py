import unittest
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures,context_features
from axiom_gtc.encoded_quantum_features import EncodedQuantumFeatures


class EncodedFeaturesTests(unittest.TestCase):
    def test_matched_and_injected_paulies(self):
        ref=QuantumFeatures();enc=EncodedQuantumFeatures()
        rng=np.random.default_rng(411)
        x=context_features(rng.integers(27,size=(5,2)));theta=rng.normal(size=16)
        expected=ref.features(x,theta)
        for i,row in enumerate(x):
            np.testing.assert_allclose(enc.features(row,theta),expected[i],rtol=0,atol=2e-14)
            for w in (1,2,3):
                np.testing.assert_allclose(enc.features(row,theta,rng=rng,component_weight=w),expected[i],rtol=0,atol=2e-14)
        # Nontrivial zero-syndrome logical errors are not silently erased.
        changes=[np.max(abs(enc.features(x[0],theta,logical_control=(i,k))-expected[0])) for i in range(8) for k in ("X","Z")]
        self.assertGreater(min(changes),1e-5)
        with self.assertRaises(ValueError):enc.features(x[0],theta,component_weight=4)

    def test_receipt_identity_and_scope(self):
        import hashlib,json
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        r=json.loads((root/'benchmarks/encoded-quantum-feature-bridge.json').read_text())
        self.assertEqual(hashlib.sha256((root/'benchmarks/qtoken-alice-receipt.json').read_bytes()).hexdigest(),r['checkpoint_sha256'])
        for path,digest in r['source_sha256'].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
        self.assertEqual((r['physical_allocated'],r['logical_encoded'],r['model_logical_active']),(64,12,8))
        self.assertEqual(sum(p['data_component_error_pairs_injected'] for p in r['panels'].values()),3648)
        for p in r['panels'].values():self.assertEqual(p['argmax_matches'],32);self.assertLess(p['probability_max_error'],2e-14)
        self.assertEqual(len(r['undetected_logical_controls']),16)
        self.assertTrue(all(c['max_probability_change']>1e-5 for c in r['undetected_logical_controls']))
