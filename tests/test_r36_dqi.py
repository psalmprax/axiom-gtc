import json
from pathlib import Path
import sys
import unittest
import numpy as np
from axiom_gtc.r36_dqi import (Gate,columns,verify_decoder,decoder_table,field_decode,coherent_dqi,
    dense_dqi,independent_polynomial,prefix_rotations,decompose_ladder,apply_gates_bits)

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from benchmark_r36_dqi import collision_control,run_fixture

class TestR36DQI(unittest.TestCase):
    def test_decoder_geometry_and_restoration(self):
        for r in (3,4,5,6):
            record=verify_decoder(r)
            self.assertEqual(record['all_syndromes_verified'],1<<(2*r))
            self.assertEqual(record['field_ladder_all_syndromes_verified'],1<<(2*r))
            self.assertEqual(record['collisions'],0)
            self.assertLess(record['field_decoder']['ccx_equivalent_ladder'],record['dictionary_direct']['ccx_equivalent_ladder'])
    def test_dense_gate_and_polynomial_amplitude(self):
        for v in (0,41,112,127):
            a,chance,collision,branches=coherent_dqi(columns(3),6,v,2,lambda s:field_decode(s,3))
            self.assertAlmostEqual(chance,1.)
            self.assertEqual(collision,0);self.assertEqual(set(branches),{0})
            np.testing.assert_allclose(a,dense_dqi(3,v),atol=1e-12,rtol=0)
            np.testing.assert_allclose(a,independent_polynomial(columns(3),6,v,2),atol=1e-12,rtol=0)
    def test_collision_is_not_silently_removed(self):
        result=collision_control()
        self.assertAlmostEqual(result['postselect_success'],9/14)
        self.assertGreater(result['unrealizable_clean_polynomial_linf'],0.1)
    def test_clean_ladder_polarities(self):
        for k in range(0,13):
            gate=Gate(k,tuple(range(k)),((1<<k)-1)//3)
            # Exact all control configurations, nonzero target alternating.
            width=k+1+max(0,k-2);n=1<<k
            idx=np.arange(n,dtype=np.uint64)
            initial=np.zeros((n,width),dtype=bool)
            initial[:,:k]=((idx[:,None]>>np.arange(k,dtype=np.uint64))&1).astype(bool)
            initial[:,k]=idx%2!=0
            expected=apply_gates_bits(initial.copy(),[gate])
            actual=decompose_ladder([gate],k+1)
            np.testing.assert_array_equal(apply_gates_bits(initial.copy(),actual),expected)
            self.assertEqual(sum(len(g.controls)==2 for g in actual),max(0,2*k-3))
    def test_frozen_receipt_and_classical_controls(self):
        path=ROOT/'docs/evidence/r36-dqi/benchmark.json';result=json.loads(path.read_text())
        for archived in result['rows']:
            actual=run_fixture(archived['r'],archived['seed'])
            self.assertEqual(actual['dqi_4096_optimal_hits'],archived['dqi_4096_optimal_hits'])
            self.assertEqual(actual['uniform_4096_optimal_hits'],archived['uniform_4096_optimal_hits'])
            self.assertEqual(actual['greedy32_best'],archived['greedy32_best'])
            self.assertEqual(actual['exact_classical_optimum'],archived['exact_classical_optimum'])
            self.assertAlmostEqual(actual['dqi_exact_optimal_probability'],archived['dqi_exact_optimal_probability'])
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):columns(2)
        with self.assertRaises(ValueError):field_decode(-1,3)
        with self.assertRaises(ValueError):coherent_dqi((1,2),0,1,1)
        with self.assertRaises(ValueError):coherent_dqi((1,2),2,4,1)
        with self.assertRaises(ValueError):coherent_dqi((1,2,3),2,0,3)
        with self.assertRaises(ValueError):Gate(0,(0,))
        with self.assertRaises(ValueError):dense_dqi(4,0)
    def test_prefix_rotation_count(self):
        for m in (7,15,31,63):
            self.assertEqual(len(prefix_rotations(m,2)),m*(m+1)//2)
