"""Frozen external-decoder receipts: exact archived counts and tamper rejection."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'docs/evidence/independent-qec-r34'
OPTIONAL=('stim','tesseract_decoder','pymatching','ldpc','numpy','scipy')

@unittest.skipUnless(all(importlib.util.find_spec(m) is not None for m in OPTIONAL),'optional independent QEC dependencies')
class TestIndependentLowNoiseReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/'scripts'))
        from benchmark_independent_low_noise import summarize
        cls.summarize=staticmethod(summarize)
        cls.manifest=json.loads((EVIDENCE/'preregistered.json').read_text())

    def test_receipt_reconstruction_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            copy=Path(td)/'independent-qec-r34'; shutil.copytree(EVIDENCE,copy)
            self.summarize(self.manifest,copy)
            actual=json.loads((copy/'summary.json').read_text())
            recorded=json.loads((EVIDENCE/'summary.json').read_text())
            # Prior original-circuit hashes are checked whenever the original
            # receipt directory is available; this temporary copy lacks it.
            actual.pop('prior_circuit_hash_matches');recorded.pop('prior_circuit_hash_matches')
            self.assertEqual(actual,recorded)
            self.assertEqual(actual['complete_rows'],actual['expected_rows'])
            f=copy/'0-0-0.npz';f.write_bytes(f.read_bytes()+b'tamper')
            with self.assertRaises(AssertionError):self.summarize(self.manifest,copy)
