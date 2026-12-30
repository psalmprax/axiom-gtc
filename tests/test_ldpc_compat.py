import unittest
from types import SimpleNamespace
from importlib.util import find_spec
from axiom_gtc.ldpc_compat import make_decoder, bp_converged


class TestCompat(unittest.TestCase):
    def test_osd_success_is_not_bp_consensus(self):
        self.assertFalse(bp_converged(SimpleNamespace(bp_converged=False, converged=True)))
        self.assertTrue(bp_converged(SimpleNamespace(converge=True)))

    @unittest.skipUnless(find_spec('ldpc'), 'optional qec extra')
    def test_real_channels_and_order(self):
        import numpy as np
        h = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
        for method, schedule, order in [('minimum_sum', 'serial', 2),
                                       ('product_sum', 'parallel', None)]:
            d = make_decoder(h, error_channel=[.1]*3, max_iter=24, bp_method=method,
                             schedule=schedule, osd_order=order)
            if order is not None:
                self.assertEqual(d.osd_order, order)
            for s in ([0, 0], [1, 0], [0, 1], [1, 1]):
                d.update_channel_probs(np.array([.02, .09, .04]))
                x = d.decode(np.array(s, dtype=np.uint8))
                np.testing.assert_array_equal((h @ x) % 2, s)
