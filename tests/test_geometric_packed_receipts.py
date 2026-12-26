import hashlib,json,unittest
from pathlib import Path

class PackedReceiptsTests(unittest.TestCase):
    def test_hashes_checkpoint_storage_and_quality_gates(self):
        root=Path(__file__).resolve().parents[1]
        for name in ("geometric-packed-transformer-receipt.json","native-geometric-packed-transformer-receipt.json","geometric-packed-loading-receipt.json","geometric-packed-transfer-receipt.json"):
            r=json.loads((root/"benchmarks"/name).read_text())
            for path,digest in r["source_sha256"].items():self.assertEqual(hashlib.sha256((root/path).read_bytes()).hexdigest(),digest)
            if "native_binary_sha256" in r:self.assertEqual(hashlib.sha256((root/"native/geometric_packed/bin/linux-x86_64/libgeometric_packed.so").read_bytes()).hexdigest(),r["native_binary_sha256"])
            for m in r["models"].values():
                for v in m["arms"].values():
                    cp=v.get("packed_checkpoint",v.get("checkpoint"))
                    if cp:
                        self.assertEqual(hashlib.sha256((root/cp["path"]).read_bytes()).hexdigest(),cp["sha256"])
                        self.assertEqual(hashlib.sha256((root/cp["metadata_path"]).read_bytes()).hexdigest(),cp["metadata_sha256"])
                        self.assertEqual((root/cp["path"]).stat().st_size+(root/cp["metadata_path"]).stat().st_size,cp["total_bytes"])
        p=json.loads((root/"benchmarks/geometric-packed-transformer-receipt.json").read_text())
        self.assertTrue(p["models"]["classical_wall"]["arms"]["orthogonal"]["quality_gate_pass"])
        self.assertFalse(p["models"]["classical_wall"]["arms"]["direct"]["quality_gate_pass"])
        n=json.loads((root/"benchmarks/native-geometric-packed-transformer-receipt.json").read_text())
        for m in n["models"].values():
            self.assertTrue(m["arms"]["fixed8_orthogonal"]["quality_gate_pass"])
            self.assertTrue(m["arms"]["fixed8_direct"]["quality_gate_pass"])
        t=json.loads((root/"benchmarks/geometric-packed-transfer-receipt.json").read_text())
        for m in t["models"].values():
            self.assertFalse(m["arms"]["orthogonal"]["quality_gate_pass"])
            self.assertTrue(m["arms"]["fixed8_orthogonal"]["quality_gate_pass"])

    def test_compound_receipts_and_explicit_tradeoff(self):
        r=Path(__file__).resolve().parents[1]
        a=json.loads((r/'benchmarks/compound-geometric-compression-receipt.json').read_text())
        b=json.loads((r/'benchmarks/compound-layout-timing-receipt.json').read_text())
        for rec in (a,b):
            for path,digest in rec['source_sha256'].items():self.assertEqual(hashlib.sha256((r/path).read_bytes()).hexdigest(),digest)
        for arm in a['arms'].values():
            cp=arm['checkpoint']
            self.assertEqual(hashlib.sha256((r/cp['path']).read_bytes()).hexdigest(),cp['sha256'])
            self.assertEqual(hashlib.sha256((r/cp['metadata_path']).read_bytes()).hexdigest(),cp['metadata_sha256'])
            self.assertGreater(arm['packed_payload_reduction_vs_original'],.65)
            self.assertGreater(arm['resident_reduction_vs_original'],.30)
            self.assertLess(arm['test_delta_vs_rank'],.005)
            self.assertLess(arm['test_delta_vs_frozen'],0)
            self.assertGreater(arm['test_delta_vs_continued_dense'],.005)
        self.assertEqual(b['models']['dense_native']['linear_MAC_per_token'],14144)
        self.assertEqual(b['models']['rank_packed_on_load_direct']['linear_MAC_per_token'],9231)
        self.assertLess(b['direct_padded_max_logit_error'],1e-5)
