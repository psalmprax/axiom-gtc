"""Fast identity and receipt regression tests; full timing replay stays opt-in."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('qec64_frozen', ROOT/'benchmarks/replay_qec64_code_sector_frozen.py')
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)


class FrozenBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = frozen.verify_identity()
        cls.receipt = json.loads(frozen.HISTORICAL.read_text())

    def test_hash_pinned_receipt_and_source(self):
        result = frozen.verify_receipt(self.receipt, self.manifest)
        self.assertEqual(result['correctness_and_counters'], 'pass')
        self.assertFalse(result['timing_performance_certified'])
        self.assertLess(result['max_error'], 2e-9)

    def test_fixed_workload_generator(self):
        frozen.verify_workload(self.manifest)
        w = self.manifest['workload']
        self.assertEqual(len(w['preparation_inputs_hex']), 9)
        self.assertEqual(len(w['trajectory_pauli_masks_hex']), 24)
        self.assertEqual(w['trajectory_pauli_masks_hex'][8], ['00000000000001ff','0000000000000000'])
        self.assertEqual(w['syndrome_invisible_logical_control_rounds_zero_based'],[8,17])
        self.assertEqual(len(w['logical_gates']),256)

    def test_manifest_and_source_mutations_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            manifest=root/'manifest.json'
            shutil.copyfile(frozen.MANIFEST_PATH,manifest)
            for path in self.manifest['source_sha256']:
                dest=root/path
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(frozen.git_bytes(ROOT, 'show', self.manifest['frozen_commit'] + ':' + path))
            frozen.verify_identity(root,manifest)
            target=root/'src/axiom_gtc/mps.py'
            target.write_bytes(target.read_bytes()+b'\n# mutation\n')
            with self.assertRaisesRegex(ValueError,'source SHA-256 mismatch'):
                frozen.verify_identity(root,manifest)
            manifest.write_bytes(manifest.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'manifest SHA-256 mismatch'):
                frozen.verify_identity(root,manifest)

    def test_wrong_git_tree_or_source_rejected(self):
        for tree, hashes in (
            ('0' * 40, self.manifest['source_sha256']),
            (self.manifest['frozen_tree'], {'src/axiom_gtc/__init__.py': '0' * 64}),
        ):
            with self.assertRaises(ValueError):
                frozen.verify_historical_sources(ROOT, self.manifest['frozen_commit'], tree, hashes)

    def test_new_replay_provenance_binding(self):
        item=deepcopy(self.receipt)
        item['replay_provenance']=frozen.replay_provenance(self.manifest)
        self.assertEqual(frozen.verify_receipt(item,self.manifest)['correctness_and_counters'], 'pass')
        item['replay_provenance']['measured_source_commit']='0'*40
        with self.assertRaises(ValueError):
            frozen.verify_receipt(item,self.manifest)

    def test_counter_and_panel_mutations_rejected(self):
        for attribute,value in [('syndromes_matched',23),('synthetic_logical_error_controls',1),('compact_logical_coefficients',3),('packed_frame_mask_bytes',17),('events',True)]:
            item=deepcopy(self.receipt)
            item['repeat_trials']['trajectories'][2][attribute]=value
            with self.subTest(attribute=attribute), self.assertRaises(ValueError):
                frozen.verify_receipt(item,self.manifest)
        item=deepcopy(self.receipt)
        item['repeat_trials']['preparation'][1]['rows'].pop()
        with self.assertRaises(ValueError):
            frozen.verify_receipt(item,self.manifest)
        item=deepcopy(self.receipt)
        item['repeat_trials']['preparation'][2]['rows'][4]['chain_steps']=168
        with self.assertRaises(ValueError):
            frozen.verify_receipt(item,self.manifest)

    def test_error_and_timing_mutations_rejected(self):
        for value in (float('nan'),float('inf'),-1,2e-9,1):
            item=deepcopy(self.receipt)
            item['repeat_trials']['trajectories'][1]['max_phase_sensitive_overlap_error']=value
            with self.subTest(value=value),self.assertRaises(ValueError):
                frozen.verify_receipt(item,self.manifest)
        item=deepcopy(self.receipt)
        item['timing_summary']['prep_ratio_of_medians']*=2
        with self.assertRaisesRegex(ValueError,'timing arithmetic'):
            frozen.verify_receipt(item,self.manifest)

    def test_timing_changes_are_not_performance_failure(self):
        def scale_times(v):
            if isinstance(v,dict):
                return {k:x*2 if k.endswith('_seconds') else scale_times(x) for k,x in v.items()}
            if isinstance(v,list):
                return [scale_times(x) for x in v]
            return v
        result=frozen.verify_receipt(scale_times(self.receipt),self.manifest)
        self.assertEqual(result['correctness_and_counters'],'pass')
        self.assertFalse(result['timing_performance_certified'])


if __name__ == '__main__':
    unittest.main()
