"""Independent statevector comparisons and exact proof replay."""
import gzip,hashlib,json,math,sys,unittest
from pathlib import Path
try:
    import torch
    import numpy as np
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(torch is not None,"optional torch CPU dependency")
class NativeProofRankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_native_ranker as n
        import stem_native_ranker_fresh as f
        cls.n=n;cls.f=f;torch.set_num_threads(1)
    def test_all_observables_independent_statevector(self):
        from axiom_gtc.native_qfeat8 import NativeQuantumFeatures
        rng=np.random.default_rng(74621);n=self.n;engine=NativeQuantumFeatures()
        for _ in range(6):
            theta=rng.uniform(-math.pi,math.pi,16);x=rng.uniform(-1,1,(32,8))
            want=engine.features(x,theta)
            a=math.pi*x/2+theta[:8];s=np.sin(a);c=np.cos(a)
            for i in range(23):
                h=np.eye(23)[i];got=np.zeros(len(x))
                for mx,mz,v in n.polynomial(theta,h):
                    term=np.full(len(x),v)
                    for q in range(8):
                        if mx&(1<<q):term*=s[:,q]
                        if mz&(1<<q):term*=c[:,q]
                    got+=term
                np.testing.assert_allclose(got,want[:,i],atol=5e-14,rtol=0)
    def test_frozen_checkpoint_native_replay(self):
        n=self.n;c=n.c;t=n.t;parts=t.dataset();a=c.fresh(parts);b=c.fresh(parts,261266,a);strict=c.fresh(parts,261268,a+b,True);fresh=c.fresh(parts,261270,a+b+strict,True)
        receipt=json.loads((ROOT/"benchmarks/stem-native-ranker-fresh-receipt.json").read_text())
        self.assertEqual(hashlib.sha256(json.dumps(fresh).encode()).hexdigest(),receipt["fresh_sha256"])
        rng=np.random.default_rng(74622)
        for seed in (261264,261265):
            for mode in ("hybrid","classical"):
                with np.load(ROOT/f"benchmarks/data/stem-cost-canonical-checkpoints/stem-cost-{mode}-{seed}.npz") as w:
                    model=c.Model(mode,w["body.0.weight"].shape[1]);model.load_state_dict({k:torch.from_numpy(w[k]) for k in w.files})
                model.eval();native=n.NativeRanker(model,mode);x=rng.uniform(-1,1,(256,native.n)).astype(np.float32)
                with torch.no_grad():np.testing.assert_allclose(native(x),model(torch.from_numpy(x)).numpy(),atol=1e-5,rtol=0)
                with self.assertRaises(ValueError):native(np.full((1,native.n),np.nan))
                for label,rows in (("strict",strict),("fresh",fresh)):
                    rank,_=self.f.lazy_rank(native);got=c.panel(rows,rank,128)
                    want=receipt["results"][label][f"{mode}_{seed}_lazy"]["runs"][0]
                    self.assertEqual((got["proved"],got["nodes"]),(want["proved"],want["nodes"]))
                rank,_=self.f.lazy_rank(native);self.assertEqual(c.panel(parts["negative"],rank,128)["proved"],0)
    def test_verified_artifacts(self):
        n=self.n;self.assertEqual(hashlib.sha256(n.LIB.read_bytes()).hexdigest(),n.LIB_SHA256)
        for receipt in ("stem-native-ranker-lean-receipt.json","stem-native-ranker-cascade-lean-receipt.json"):
            r=json.loads((ROOT/"benchmarks"/receipt).read_text())
            for path,v in r["files"].items():
                self.assertEqual(hashlib.sha256(gzip.decompress((ROOT/(path+".gz")).read_bytes())).hexdigest(),v["sha256"])
                self.assertEqual(v["axiom_free"],v["declarations"]);self.assertEqual(v["exit_code"],0)
            self.assertTrue(all(v["rejected"] for v in r["negative_controls"].values()))
    def test_cascade_budget_and_proof(self):
        from stem_native_ranker_cascade import cascade
        n=self.n;t=n.t
        rows=[t.I(t.P,t.P),t.I(t.P,t.Q),t.I(t.A(t.P,t.Q),t.Q)]
        terms=[];r=cascade(rows,n.old.heuristic,first=2,cap=8,proofs=terms)
        self.assertEqual(r["proved"],2);self.assertLessEqual(r["nodes"],24)
        self.assertTrue(all(t.check(g,p) for g,p in terms))
        with self.assertRaises(ValueError):cascade(rows,n.old.heuristic,8,8)
