"""Curriculum coverage, exact reference checks, and checkpoint replay."""
import hashlib
import json
from pathlib import Path
import random
import sys
import unittest
try:
    import torch
    import numpy as np
    import sympy as sp
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]
@unittest.skipUnless(torch is not None, "optional CPU PyTorch and SymPy")
class AdvancedStemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/"benchmarks"))
        import stem_advanced_curriculum as c
        cls.c=c;torch.set_num_threads(1)
    def test_curriculum_and_splits(self):
        c=self.c;parts=c.dataset()
        self.assertEqual(len(c.TASKS),30);self.assertEqual(len({t["domain"] for t in c.TASKS.values()}),12)
        for k,r in parts.items():
            prompts={tuple(x[0]) for x in r};self.assertEqual(len(prompts),len(r))
            keys={(x[2],tuple(sorted(x[3].items()))) for x in r}
            for j,s in parts.items():
                if j!=k:self.assertFalse(keys&{(x[2],tuple(sorted(x[3].items()))) for x in s})
            for prompt,answer,task,binding in r:
                vals={role:i+1 for i,role in enumerate(binding)}
                self.assertEqual(c.bind_values(prompt,{binding[k]:v for k,v in vals.items()}),vals)
    def test_reference_calculus_and_all_plans(self):
        c=self.c;rng=random.Random(222);x=sp.Symbol("x")
        for task,v in c.TASKS.items():
            for _ in range(10):
                args=c.values(task,rng,True);ref=c.reference(task,args)
                self.assertEqual(c.execute(v["plan"]+["EOS"],args),ref)
                if task in ("derivative","second_derivative"):
                    sym=sp.diff(args["coef"]*x**args["power"],x,1 if task=="derivative" else 2).subs(x,args["point"])
                    self.assertEqual(ref,sym)
                if task=="integral":
                    sym=sp.integrate(args["coef"]*x**args["power"],(x,0,args["bound"]));self.assertEqual(ref,sym)
                if task=="chain":
                    sym=sp.diff((args["slope"]*x+args["offset"])**2,x).subs(x,args["point"]);self.assertEqual(ref,sym)
        self.assertIsNone(c.execute(["2","0","/","EOS"],{}))
        self.assertIsNone(c.execute(["2","EOS","+"],{}))
    def test_replay_checkpoints(self):
        c=self.c;r=json.loads((ROOT/"benchmarks/stem-advanced-curriculum-receipt.json").read_text());parts=c.dataset()
        self.assertEqual(r["data_sha256"],hashlib.sha256(json.dumps(parts,sort_keys=True).encode()).hexdigest())
        for arms in r["seeds"].values():
            for mode,a in arms.items():
                path=ROOT/a["checkpoint"];self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),a["sha256"])
                m=c.PlanTransformer(mode)
                with np.load(path) as arrays:m.load_state_dict({k:torch.from_numpy(arrays[k]) for k in arrays.files})
                got=c.evaluate(m,parts["test"])
                self.assertEqual(got["domains"],a["test"]["domains"]);self.assertEqual(got["tasks"],a["test"]["tasks"])
