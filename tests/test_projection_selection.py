import itertools
from random import Random
import unittest

from axiom_gtc import ProjectionRouteProfile, select_projection_route

SCOPE = 'c'*64


def profile(name, setup, call, *, rss=None, storage=None, scope=SCOPE, clock='cpu'):
    return ProjectionRouteProfile(name, scope, clock, setup, call, rss, storage)


class ProjectionSelectionTests(unittest.TestCase):
    def test_short_long_overlap_and_margin(self):
        rows = [profile('packed', (700, 800), (5, 6)),
                profile('indexed', (0, 100), (40, 50))]
        self.assertEqual(select_projection_route(rows, expected_calls=1).route, 'indexed')
        self.assertIsNone(select_projection_route(rows, expected_calls=18).route)
        result = select_projection_route(rows, expected_calls=100)
        self.assertEqual(result.route, 'packed')
        self.assertEqual(result.eligible_totals_ns,
                         (('indexed', 4000, 5100), ('packed', 1200, 1400)))
        self.assertIsNone(select_projection_route(rows, expected_calls=100,
                                                  minimum_saving_bps=6500).route)
        self.assertEqual(select_projection_route(rows, expected_calls=100,
                                                 minimum_saving_bps=6499).route, 'packed')

    def test_optional_default_comparison_does_not_claim_a_fastest_route(self):
        rows = [profile('indexed', (0,0), (100,110), rss=1000),
                profile('packed', (0,0), (40,60), rss=1100),
                profile('other', (0,0), (50,65), rss=1250)]
        self.assertIsNone(select_projection_route(rows, expected_calls=10).route)
        result = select_projection_route(rows, expected_calls=10, default_route='indexed',
                                         minimum_saving_bps=3999)
        self.assertEqual((result.route,result.reason),('packed','strict_saving_vs_default'))
        for default,margin in (('indexed',4000),('packed',0),('other',0)):
            self.assertIsNone(select_projection_route(
                rows, expected_calls=10,default_route=default,minimum_saving_bps=margin).route)
        blocked = select_projection_route(rows, expected_calls=10,default_route='indexed',
                                          max_observed_peak_rss_bytes=1000)
        self.assertEqual((blocked.route,blocked.reason),('indexed','only_admitted_route'))
        for invalid in ('unknown',42):
            with self.assertRaises(ValueError):
                select_projection_route(rows, expected_calls=10,default_route=invalid)

    def test_peak_and_resident_caps_are_not_interchangeable(self):
        rows = [profile('indexed', (1, 1), (10, 10), rss=1000),
                profile('packed', (100, 100), (1, 1), rss=2000, storage=200)]
        picked = select_projection_route(rows, expected_calls=20, max_resident_plan_bytes=200)
        self.assertEqual(picked.reason, 'only_admitted_route')
        self.assertEqual(picked.route, 'packed')
        self.assertEqual(picked.rejected, (('indexed', (('resident_plan', 'unmeasured'),)),))
        rejected = select_projection_route(rows, expected_calls=20,
                                           max_resident_plan_bytes=200,
                                           max_observed_peak_rss_bytes=1999)
        self.assertEqual(rejected.reason, 'no_admitted_route')
        self.assertEqual(rejected.rejected[1], ('packed', (('peak_rss', 'over_cap'),)))
        self.assertIsNone(rejected.route)

    def test_rejects_bad_or_incomparable_data(self):
        a = profile('base', (0, 0), (1, 2))
        for kw in ({'expected_calls':0}, {'expected_calls':False}, {'expected_calls':10_000_001},
                   {'expected_calls':1,'minimum_saving_bps':10_000},
                   {'expected_calls':1,'max_resident_plan_bytes':-1}):
            with self.assertRaises((ValueError,TypeError)):
                select_projection_route([a,a], **kw)
        for rows in ([a], [a,a], [a,7],
                     [a,profile('b',(0,0),(1,2),scope='a'*64)],
                     [a,profile('b',(0,0),(1,2),clock='wall')]):
            with self.assertRaises((ValueError,TypeError)):
                select_projection_route(rows, expected_calls=1)
        for interval in ((2,1), (0, 1<<63), (False, 1), [0,1]):
            with self.assertRaises((ValueError,TypeError)):
                profile('a', interval, (0,0))
        with self.assertRaises(ValueError):
            profile('a', (0,0), (0,0),scope='A'*64)
        consumed = []
        def profiles():
            for i in itertools.count():
                consumed.append(i)
                yield a
        with self.assertRaises(ValueError):
            select_projection_route(profiles(), expected_calls=1)
        self.assertEqual(len(consumed), 9)

    def test_random_permutation_and_winner_oracle(self):
        rng = Random(29901)
        for _ in range(250):
            rows = []
            for name in ('base','packed','native'):
                low, work = rng.randrange(50), rng.randrange(20)
                rows.append(profile(name,(low,low+rng.randrange(20)),(work,work+rng.randrange(10))))
            reuse, bps = rng.randrange(1,80), rng.randrange(10_000)
            def call(seq):
                return select_projection_route(seq, expected_calls=reuse, minimum_saving_bps=bps)
            result = call(rows)
            self.assertEqual(result,call(reversed(rows)))
            winners = [a.route for a in rows if all(
                (a.setup_ns[1]+reuse*a.call_ns[1])*10_000 <
                (b.setup_ns[0]+reuse*b.call_ns[0])*(10_000-bps) for b in rows if a is not b)]
            self.assertEqual(result.route, next(iter(winners),None))
