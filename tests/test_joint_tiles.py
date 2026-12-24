import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from axiom_gtc.byte_decoder import initialize
from axiom_gtc.tile_prefill import Prefill, NativeDecoder
try:
    from axiom_gtc import tile_study as study
except ModuleNotFoundError as e:
    if e.name not in ("axiom_loop", "scientia_x", "metrology"):
        raise
    study = None


@unittest.skipIf(study is None, "optional sibling checkouts unavailable")
class Studies(unittest.TestCase):
    def setUp(self):
        try:
            self.s = Prefill(NativeDecoder(initialize(132), packed=True, blocked=True, int8=True))
        except (RuntimeError, FileNotFoundError) as exc:
            self.skipTest(str(exc))
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.directory = Path(td.name)
        self.data = [bytes([j])*19 for j in range(96)]

    def tune(self, start=0):
        return study.study(self.s, self.data[start:start+8], self.data[start+8:start+32],
                           self.directory, budget=5)

    def test_memory_isolation_and_damage(self):
        a = self.tune()
        self.assertEqual(a["priors"], 0)
        with self.assertRaises(ValueError):
            self.tune()
        b = self.tune(32)
        self.assertEqual(b["priors"], 1)
        key = b["key"]
        for field in ("weights", "length", "bits", "binary", "cpu"):
            self.assertEqual(study.read_history(self.directory, dict(key, **{field:"x"})), [])
        p = next(self.directory.glob("*.json"))
        obj = json.loads(p.read_text())
        obj["history"][-1]["rows"][0]["ns"]["trial"] = -1
        obj["checksum"] = study.digest([obj["key"], obj["history"]])
        p.write_text(json.dumps(obj))
        with self.assertRaises(ValueError):
            study.dispatch(self.s, 19, self.directory)

    def test_bad_output_blocks_write(self):
        self.tune()
        path = next(self.directory.glob("*.json"))
        source = path.read_bytes()
        with patch.object(Prefill, "__call__", return_value=np.zeros((19,256), dtype="f")):
            with self.assertRaises(ArithmeticError):
                self.tune(32)
        self.assertEqual(source, path.read_bytes())
        self.assertEqual(self.s.decoder._pos, 0)

    def test_fallback_and_mismatch(self):
        f = study.dispatch(self.s, 19, self.directory)
        d = self.s.decoder
        x = self.data[77]
        expected = np.stack([d.step(v) for v in x])
        d.reset()
        out = np.vstack((f(x[:5]), f(x[5:])))
        np.testing.assert_array_equal(expected, out)
        with self.assertRaises(ValueError):
            self.tune()
        self.assertEqual(d._pos, 19)

    def test_isolated_win_requires_replication(self):
        from metrology.paired_latency import decide
        self.tune()
        self.tune(32)
        key = study.identity(self.s, 19)
        saved = study.read_history(self.directory, key)
        # Rebuild a controlled example with two matching nominations.
        for item in saved:
            item["probes"] = [dict(tiles=[6, 6, 4, 3], pairs=[[100, 80]]*8),
                              dict(tiles=[10, 9], pairs=[[100, 50]]*8)]
            methods = [[1]*19, [6, 6, 4, 3], [10, 9]]
            item["plan"]["methods"] = [study.digest([key, p]) for p in methods]
            item["commitment"] = study.digest(item["plan"])
            for row in item["rows"]:
                row["ns"] = dict(base=100, fixed=80, trial=50)
            item["result"] = decide(item["plan"], item["commitment"], item["rows"])
        self.assertEqual(study.selection(saved[:1], key), (6, 6, 4, 3))
        self.assertEqual(study.selection(saved, key), (10, 9))
        for row in saved[-1]["rows"]:
            row["ns"]["trial"] = 130
        item = saved[-1]
        item["result"] = decide(item["plan"], item["commitment"], item["rows"])
        self.assertEqual(study.selection(saved, key), (6, 6, 4, 3))

    def test_tail_regression_withdraws_only_the_measured_route(self):
        def measured(session, x, route, target):
            return (100 if max(route) == 1 else 60 if max(route) == 6 else 80), target
        with patch.object(study, "_time", measured):
            r = self.tune()
        self.assertEqual(r["winner"], "fixed")
        a = dict(key=r["key"], selected=r["selected"], speedup=2., wins=22,
                 history_digest=study.digest(study.read_history(self.directory, r["key"])),
                 pairs=[dict(input=str(i), first=i%2, ns=[100, 50 if i<22 else 120],
                             output=["c"*64]*2) for i in range(24)])
        self.assertTrue(study.audit(self.directory, a, withdraw=True)["regressed"])
        with patch.object(Prefill, "__call__", return_value=None) as call:
            study.dispatch(self.s, 19, self.directory)(self.data[1])
            self.assertEqual(call.call_args.args[1], (1,)*19)
        a["pairs"][1]["input"] = "0"
        with self.assertRaises(ValueError):
            study.audit(self.directory, a)
