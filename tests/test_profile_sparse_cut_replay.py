"""Development profile checks must reject incorrect exact bound claims."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest
from unittest.mock import patch


_spec = spec_from_file_location(
    "profile_sparse_cut_replay",
    Path(__file__).resolve().parents[1] / "scripts" / "profile_sparse_cut_replay.py",
)
profile = module_from_spec(_spec)
_spec.loader.exec_module(profile)


class ProfileClaimTests(unittest.TestCase):
    def test_exact_bounds_are_recorded_in_all_profiles(self):
        for case in profile.CASES:
            with self.subTest(case=case[0]):
                row = profile.sample(case)
                upper, lower = profile.EXPECTED_BOUNDS[case[0]]
                self.assertEqual(row["log_upper"], [upper.numerator, upper.denominator])
                self.assertEqual(row["rank_lower"], lower)

    def test_mutated_exact_claims_are_rejected(self):
        for case in profile.CASES:
            payload, _ = profile.fixture(case)
            correct = profile.verify_sparse_json(payload)
            for field in ("observed_rank", "source_rank", "rank_lower", "log_upper"):
                with self.subTest(case=case[0], field=field):
                    wrong = dict(correct)
                    wrong[field] += 1
                    with patch.object(profile, "verify_sparse_json", return_value=wrong):
                        with self.assertRaisesRegex(AssertionError, "exact cut-bound"):
                            profile.sample(case)
