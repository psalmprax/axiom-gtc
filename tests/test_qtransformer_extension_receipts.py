import hashlib,json,unittest
from pathlib import Path

class ExtensionReceipts(unittest.TestCase):
    def test_native_and_training_receipt_identity(self):
        r=Path(__file__).resolve().parents[1]
        for name in ('native-qfeat8-receipt.json','native-hybrid-qtransformer-receipt.json','encoded-hybrid-qtransformer-receipt.json','sparse-causal-qtransformer-receipt.json','sparse-causal-qtransformer-second-seed.json'):
            x=json.loads((r/'benchmarks'/name).read_text())
            for path,digest in x['source_sha256'].items():self.assertEqual(hashlib.sha256((r/path).read_bytes()).hexdigest(),digest)
            if 'native_binary_sha256' in x:
                self.assertEqual(hashlib.sha256((r/'native/qfeat8/bin/linux-x86_64/libqfeat8.so').read_bytes()).hexdigest(),x['native_binary_sha256'])
            if 'checkpoint_path' in x:
                self.assertEqual(hashlib.sha256((r/x['checkpoint_path']).read_bytes()).hexdigest(),x['checkpoint_sha256'])
                self.assertEqual(sum(a['ideal_recovery_rounds'] for a in x['panels'].values()),7296)
                for a in x['panels'].values():self.assertEqual(a['argmax_matches'],x['targets'])
            for mode in ('native_hybrid','hybrid','classical'):
                if mode not in x:continue
                for field in ('matched','wall_matched'):
                    if field not in x[mode]:continue
                    y=x[mode][field]['checkpoint'];self.assertEqual(hashlib.sha256((r/y['path']).read_bytes()).hexdigest(),y['sha256'])
                    self.assertEqual(x[mode][field]['test']['targets'],20324)
        first=json.loads((r/'benchmarks/hybrid-quantum-transformer-receipt.json').read_text())
        native=json.loads((r/'benchmarks/native-hybrid-qtransformer-receipt.json').read_text())
        self.assertEqual(first['arms']['hybrid']['matched_batch_start_sha256'],native['native_hybrid']['matched_batch_start_sha256'])
        self.assertAlmostEqual(first['arms']['hybrid']['matched']['test']['nll'],native['native_hybrid']['matched']['test']['nll'],places=4)
