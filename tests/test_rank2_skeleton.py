import builtins
from fractions import Fraction
import random
import unittest
from unittest.mock import patch

from axiom_gtc.rank2_skeleton import (
    Rank2SkeletonCertificate,
    discover_rank2_skeleton,
    prepare_rank2_skeleton,
    verify_rank2_skeleton,
)


class Rank2SkeletonTests(unittest.TestCase):
    def test_pure_verification_and_preparation(self):
        a = ((2, 0), (0, 3), (4, 9))
        original = builtins.__import__
        def without_numpy(name, *args, **kwargs):
            if name == "numpy" or name.startswith("numpy."):
                raise AssertionError("certificate proof imported NumPy")
            return original(name, *args, **kwargs)
        with patch.object(builtins, "__import__", without_numpy):
            cert = discover_rank2_skeleton(a)
            self.assertEqual(cert, Rank2SkeletonCertificate((0, 1), (0, 1)))
            self.assertTrue(verify_rank2_skeleton(a, cert))
            self.assertTrue(callable(prepare_rank2_skeleton(a, cert)))

    def test_forgery_and_modular_alias_rejected(self):
        a = ((1, 0, 0), (0, 1, 0), (0, 0, 257))
        for cert in (Rank2SkeletonCertificate((0, 1), (0, 1)),
                     Rank2SkeletonCertificate((0, 1), (0, 0)),
                     Rank2SkeletonCertificate(((0,), 1), (0, 1)),
                     Rank2SkeletonCertificate((), ())):
            self.assertFalse(verify_rank2_skeleton(a, cert))
            with self.assertRaises(ValueError):
                prepare_rank2_skeleton(a, cert)
        self.assertFalse(verify_rank2_skeleton(((Fraction(2),),), Rank2SkeletonCertificate((0,), (0,))))

    def _np(self):
        try:
            import numpy
        except ImportError:
            self.skipTest("NumPy optional")
        return numpy

    def test_high_bound_integer_lane_and_overflow_controls(self):
        np = self._np()
        f = prepare_rank2_skeleton(((1, 0), (0, 1), (1, 1)))
        x = (1 << 53) + 1
        self.assertEqual(f(np.array([[x], [-2]],dtype=np.int64)).tolist(), [[x],[-2],[x-2]])
        with self.assertRaises(ValueError):
            f(np.array([[(1 << 63)-1], [1]],dtype=np.int64))
        with self.assertRaises(ValueError):
            f(np.array([[1.0], [1.0]],dtype=np.float64))

    def test_nonunit_divisor_replay(self):
        np = self._np()
        a = ((2, 0), (0, -3), (1, 1))
        f = prepare_rank2_skeleton(a)
        self.assertEqual(f(np.array([[3, -7], [5, 2]],dtype=np.int64)).tolist(),
                        [[6,-14],[-15,-6],[8,-5]])

    def test_constructed_oracle_rectangular(self):
        np = self._np()
        rng = random.Random(918833)
        for _ in range(250):
            m,k,n,r=(rng.randrange(1,11),rng.randrange(1,11),rng.randrange(1,9),rng.randrange(3))
            u=[[rng.randint(-9,9) for _ in range(r)] for _ in range(m)]
            v=[[rng.randint(-13,13) for _ in range(k)] for _ in range(r)]
            a=tuple(tuple(sum(u[i][p]*v[p][j] for p in range(r)) for j in range(k)) for i in range(m))
            b=np.array([[rng.randrange(-11,12) for _ in range(n)] for _ in range(k)],dtype=np.int64)
            want=[[sum(a[i][p]*int(b[p,j]) for p in range(k)) for j in range(n)] for i in range(m)]
            self.assertEqual(prepare_rank2_skeleton(a)(b).tolist(),want)
