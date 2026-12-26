"""Reproduce the cross-engine admission and resource-limit controls."""
import importlib.util
import json
from pathlib import Path
import unittest
HERE=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('virtual_quantum_benchmark',HERE/'benchmarks/virtual_quantum_benchmark.py')
bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)

class VirtualQuantumTest(unittest.TestCase):
    def test_exact_clifford_and_phase_interference(self):
        r=bench.compare(3,[('H',0),('CX',0,2),('S',0),('H',1),('Z',1),('H',1)],with_sparse=True)
        self.assertTrue(r['mps_admitted'])
        self.assertLess(r['sparse_l2_error'],bench.ATOL)
        self.assertEqual(r['sparse_exact_probability_mass'],'1')
        r=bench.compare(3,[('H',0),('T',0),('CX',0,2),('H',0)])
        self.assertTrue(r['mps_admitted'])
    def test_large_analytic_and_budget_control(self):
        x=bench.large_families()
        self.assertEqual(x['64_qubit_ghz_clifford_exact_sparse']['support'],2)
        self.assertEqual(x['64_qubit_ghz_with_T_mps']['coefficient_bytes'],8064)
        self.assertEqual(x['64_qubit_dense_support_product_with_T_mps']['coefficient_bytes'],2048)
        self.assertTrue(x['sparse_expanding_support_negative_control']['state_unchanged'])
    def test_noncompressible_rejected(self):
        x=bench.entanglement_control()
        self.assertFalse(x['rank256_bond128']['mps_admitted'])
        self.assertFalse(x['rank256_bond8']['mps_admitted'])
        self.assertTrue(x['rank16_bond16']['mps_admitted'])
    def test_pinned_receipt(self):
        d=json.loads((HERE/'benchmarks/virtual-quantum-benchmark.json').read_text())
        self.assertEqual(d['backend_commit'],'1a415ed21be82267e7abbf47b7541ab396ac1b1b')
        self.assertEqual(len(d['dense_reference_panel']),32)
        self.assertTrue(all(x['mps_admitted'] for x in d['dense_reference_panel']))
        self.assertEqual(sum('sparse_l2_error' in x for x in d['dense_reference_panel']),16)

if __name__=='__main__':unittest.main()
