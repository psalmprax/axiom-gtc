"""Cross-module validation of all integrated routes; not a model benchmark."""
import hashlib,json,sys,tempfile,unittest
from pathlib import Path
try:
    import torch
except ImportError:
    torch=None
ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(torch is not None,"optional torch CPU dependency")
class IntegratedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"));torch.set_num_threads(1)
        import stem_integrated_discovery as d
        import stem_integrated_proof_benchmark as p
        import stem_workflow_evolution as w
        cls.d=d;cls.p=p;cls.w=w
    def test_bad_program_and_rehashed_memory(self):
        d=self.d;self.assertIsNone(d.cert("triangle",["base","height","+","EOS"]))
        m=d.PlanMemory("test-model");self.assertTrue(m.admit("triangle",["base","height","*","2","/","EOS"]))
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"mem.json";m.save(p);self.assertEqual(d.PlanMemory.load(p,"test-model").query("triangle"),["base","height","*","2","/","EOS"])
            with self.assertRaises(ValueError):d.PlanMemory.load(p,"other")
            r=json.loads(p.read_text());r["records"]["triangle"]["plan"]=["base","height","+","EOS"];r["digest"]=d.digest({k:r[k] for k in ("schema","model_id","records")});p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):d.PlanMemory.load(p,"test-model")
    def test_adaptive_model_replay_and_verified_primitive(self):
        import axiom_gtc.stem_geometric_adaptive as a
        d=self.d;path=ROOT/"benchmarks/data/stem-geometric-adaptive-checkpoints/geometry_adaptive_hybrid.npz"
        config=json.loads(path.with_suffix(".json").read_text());m=a.load_plan_model(path,config)
        row=next(r for r in d.task_rows() if r[2]=="triangle")
        plan=a.generate_plan(m,row[0],d.c.TOKENS);self.assertIsNotNone(d.cert("triangle",plan))
    def test_independent_kripke_and_workflow_controls(self):
        p=self.p;w=self.w;t=p.t;goal=t.I(t.I(t.I("P","Q"),"P"),"P")
        model,_=p.countermodel(goal);self.assertIsNotNone(model);self.assertTrue(p.ind.verify_model(goal,model))
        self.assertIsNone(p.countermodel(t.I("P","P"))[0])
        for bad in (w.Workflow("arbitrary_code"),w.Workflow("hybrid",first_budget=33),w.Workflow("symbolic","symbolic",False,16)):
            with self.assertRaises(ValueError):bad.validate()
        with tempfile.TemporaryDirectory() as td:
            mem=p.train_memory(Path(td)/"proofs.json");native,_=p.native("hybrid");rank,_=p.f.lazy_rank(native)
            out=w.process(t.I("P","P"),w.Workflow("hybrid",memory=True),{"hybrid":rank},mem)
            self.assertEqual(out["status"],"proved");self.assertLessEqual(out["nodes"],32);self.assertTrue(p.ind.check_proof(t.I("P","P"),out["proof"]))
    def test_actual_lean_audits(self):
        for file in ("stem-integrated-proof-lean-receipt.json","stem-integrated-extra-lean-receipt.json"):
            r=json.loads((ROOT/"benchmarks"/file).read_text())
            self.assertTrue(all(v["rejected"] for v in r["negative_controls"].values()))
            for path,v in r["files"].items():
                self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),v["sha256"]);self.assertEqual(v["axiom_free"],v["declarations"]);self.assertEqual(v["exit_code"],0)
    def test_paper_inspired_archive_preserves_failed_mutations(self):
        import gzip
        import stem_workflow_asgm as a
        path=ROOT/"benchmarks/stem-workflow-asgm-receipt.json.gz"
        r=json.loads(gzip.decompress(path.read_bytes()))
        self.assertEqual(r["scored_nodes"],15)
        self.assertEqual(r["attempts"],len(r["evolution_memory"]))
        self.assertTrue(any(x["outcome"]=="rejected_duplicate" for x in r["evolution_memory"]))
        self.assertTrue(any(x["outcome"]=="regressed" for x in r["evolution_memory"]))
        self.assertEqual(r["fresh_prior_alpha_classes"],1239)
        self.assertEqual(r["fresh_positive_cases"],120)
        self.assertEqual(r["selected"],r["archive"][r["selected_id"]]["workflow"])
        for x in r["archive"]:a.w.Workflow(**x["workflow"]).validate()
        for arm,v in r["outcomes"].items():
            for section,report in v.items():
                self.assertTrue(all(x["status"]=="abstain" or ((x["status"]=="proved")==x["expected"]) for x in report["rows"]))
                self.assertTrue(all(x["nodes"]<=32 for x in report["rows"]))
        lr=json.loads((ROOT/"benchmarks/stem-workflow-asgm-lean-receipt.json").read_text())
        for path,v in lr["files"].items():
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),v["sha256"]);self.assertEqual(v["axiom_free"],v["declarations"]);self.assertEqual(v["exit_code"],0)
