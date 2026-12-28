import unittest
import json
from pathlib import Path
from axiom_gtc.axiom_ir_orbit import conjugates, minor_screen


class OrbitTests(unittest.TestCase):
    def test_orbit_and_odd_lifts(self):
        for d in (12,24):
            src = json.loads((Path(__file__).parents[1]/"docs/evidence/axiom-ir-r2"/
                              f"gf{d}-r2-final-mul.json").read_text())
            forms = list(conjugates(src["field"],src["source_tensor"],src["terms"]))
            self.assertEqual(len(forms),d)
            self.assertEqual(forms[0][1],tuple(map(tuple,src["terms"])))
            for row in minor_screen(src["source_tensor"]):
                self.assertEqual(row["rank_mod_2"],d)
                self.assertEqual(row["determinant"]%2,1)

    def test_rank_defect(self):
        self.assertTrue(all(r["determinant"] is None for r in minor_screen([[0,0],[0,0]])))
        with self.assertRaises(ValueError):
            minor_screen([[True]])
