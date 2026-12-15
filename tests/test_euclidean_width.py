from fractions import Fraction as Q
from itertools import product
import unittest

from axiom_gtc import normalized_mean_width, planar_cost_interval, shared_index_price_bounds


class MeanWidthTest(unittest.TestCase):
    def test_constant_and_segment(self):
        same = normalized_mean_width([(4, 4), (4, 4)])
        self.assertEqual((same.lower, same.upper, same.squared), (0, 0, ()))
        broad = normalized_mean_width([(4, 4), (1, 1), (3, 3), (4, 4)], bits=8)
        tight = normalized_mean_width([(4, 4), (1, 1), (3, 3), (4, 4)], bits=60)
        self.assertEqual((tight.affine_rank_at_least, tight.exact_scale, tight.squared), (1, 1, (18,)))
        self.assertLessEqual(broad.lower, tight.lower)
        self.assertLessEqual(tight.upper, broad.upper)
        self.assertLessEqual(tight.lower**2, 18)
        self.assertGreaterEqual(tight.upper**2, 18)
        self.assertLessEqual(tight.upper-tight.lower, Q(1, 1 << 60))
        horizontal = normalized_mean_width([(0, 1), (Q(3, 7), 1)])
        self.assertLessEqual(horizontal.lower, Q(3, 7))
        self.assertGreaterEqual(horizontal.upper, Q(3, 7))

    def test_embedded_planar_square_and_interior(self):
        square = [(0, 0, 0), (1, 2, 2), (2, 1, -2), (3, 3, 0), (Q(3, 2), Q(3, 2), 0)]
        result = normalized_mean_width(square)
        self.assertEqual((result.lower, result.upper, result.affine_rank_at_least), (6, 6, 2))
        self.assertEqual(result.squared, (9, 9, 9, 9))
        self.assertEqual(result, normalized_mean_width(square[::-1] + [square[0]]))
        triangle = normalized_mean_width([(0, 0), (1, 0), (0, 1), (Q(1, 4), Q(1, 4))])
        self.assertEqual((triangle.exact_scale, sorted(triangle.squared)), (Q(1, 2), [1, 1, 2]))

    def test_full_rank_axis_aligned_box_can_be_certified(self):
        cube = list(product((0, 1), repeat=3))
        result = normalized_mean_width(cube)
        self.assertEqual((result.affine_rank_at_least, result.upper, result.squared), (3, 3, None))
        self.assertLessEqual(result.lower, 3)
        translated = [(x+9, y-2, z+4) for x, y, z in cube]
        self.assertEqual(normalized_mean_width(translated), result)
        small = Q(1, 1000)
        thin = normalized_mean_width(list(product((0, 1), (0, 1), (0, small))))
        actual = 2 + small  # independent separability of axis-box width
        self.assertLessEqual(thin.lower, actual)
        self.assertGreaterEqual(thin.upper, actual)
        self.assertGreater(thin.lower, Q(19, 10))
        self.assertLessEqual(thin.upper, actual)

    def test_higher_dimensional_rational_rotation(self):
        # Cauchy half-perimeter for a triangle in a 16-dimensional site space.
        axes = [(Q(3, 5), Q(4, 5)), (Q(-4, 5), Q(3, 5))]
        triangle = [(0, 0), *axes]
        result = normalized_mean_width([p + (0,)*14 for p in triangle])
        self.assertEqual((result.affine_rank_at_least, sorted(result.squared)), (2, [1, 1, 2]))

    def test_single_shared_index_price(self):
        points = [(0, 0), (3, 0), (3, 1), (0, 1)]
        self.assertEqual(shared_index_price_bounds(points, 8), (12, 12))
        self.assertEqual(shared_index_price_bounds(points, 1), (0, 0))
        self.assertEqual(shared_index_price_bounds(points, 3), planar_cost_interval(points, 3))
        lifted = [p + (Q(4, 3),) for p in points]
        self.assertEqual(shared_index_price_bounds(lifted, 3), shared_index_price_bounds(points, 3))
        for bad in (0, True, 1 << 64, Q(3)):
            with self.assertRaises(ValueError):
                shared_index_price_bounds(points, bad)

    def test_rejects_malformed_and_oversized_inputs(self):
        for sites in ([], [()], [[0], [1, 2]], [[True]], [[0.0]], [[2**128]],
                      [[Q(1, 2**128)]], [(0,)*17], [(0,)]*257, [None]):
            with self.subTest(sites=str(sites)[:40]), self.assertRaises(ValueError):
                normalized_mean_width(sites)
        for bits in (True, 7, 81, Q(8)):
            with self.assertRaises(ValueError):
                normalized_mean_width([(0,)], bits=bits)


if __name__ == "__main__":
    unittest.main()
