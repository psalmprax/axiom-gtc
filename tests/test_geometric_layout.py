from fractions import Fraction
import unittest

from axiom_gtc import compare_shared_index_layouts


class SharedIndexLayoutTests(unittest.TestCase):
    def test_same_capacity_and_incidence_different_geometry(self):
        edges = [(4, (0, 1)), (2, (1, 2))]
        result = compare_shared_index_layouts([[(0,), (1,), (4,)], [(0,), (4,), (1,)]], edges)
        self.assertEqual([(x.lower, x.upper) for x in result.prices], [(5, 5), (11, 11)])
        self.assertEqual(result.separated_winner, 0)
        reversed_result = compare_shared_index_layouts([[(0,), (4,), (1,)], [(0,), (1,), (4,)]], edges)
        self.assertEqual(reversed_result.separated_winner, 1)

    def test_tied_or_overlapping_intervals_do_not_select(self):
        tied = compare_shared_index_layouts([[(0,), (1,)], [(4,), (3,)]], [(3, (0, 1))])
        self.assertEqual(tied.prices[0], tied.prices[1])
        self.assertIsNone(tied.separated_winner)
        nearly_tied = compare_shared_index_layouts(
            [[(0,), (Fraction(1, 300),)], [(0,), (Fraction(1, 301),)]], [(2, (0, 1))], bits=8)
        self.assertIsNone(nearly_tied.separated_winner)
        fine = compare_shared_index_layouts(
            [[(0,), (Fraction(1, 300),)], [(0,), (Fraction(1, 301),)]], [(2, (0, 1))], bits=40)
        self.assertEqual(fine.separated_winner, 1)

    def test_planar_multi_site_duplicate_index_rows_count_twice(self):
        a = [(0, 0), (0, 1), (2, 1), (2, 0)]
        result = compare_shared_index_layouts([a], [(4, (0, 1, 2, 3))] * 2)
        self.assertEqual((result.prices[0].lower, result.prices[0].upper), (12, 12))
        self.assertEqual(result.separated_winner, 0)

    def test_invalid_inputs_and_aggregate_proxy(self):
        a = [[(0,), (1,), (2,)]]
        for edge in ((0, (0, 1)), (2, (2, 1)), (2, (1, 1)), (2, (0, True)),
                     (2, (0, 3)), (2, (1,)), (2,)):
            with self.subTest(edge=edge), self.assertRaises(ValueError):
                compare_shared_index_layouts(a, [edge])
        with self.assertRaises(ValueError):
            compare_shared_index_layouts(a + [[(1, 0)] * 3], [])
        big_layout = [tuple(i for _ in range(16)) for i in range(64)]
        with self.assertRaisesRegex(ValueError, "work proxy"):
            compare_shared_index_layouts([big_layout] * 16, [(2, tuple(range(64)))])


if __name__ == "__main__":
    unittest.main()
