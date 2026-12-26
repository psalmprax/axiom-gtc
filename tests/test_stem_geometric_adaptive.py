import hashlib
import json
from pathlib import Path
import sys
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmarks'))

@unittest.skipIf(torch is None,'opt-in PyTorch CPU dependency')
class GeometricAdaptiveTests(unittest.TestCase):
    def setUp(self):
        import stem_advanced_curriculum as c
        from axiom_gtc.stem_geometric_adaptive import load_plan_model, AdaptiveCausalQuantumFFN
        self.c=c;self.route=AdaptiveCausalQuantumFFN
        path=ROOT/'benchmarks/data/stem-advanced-canonical-checkpoints/stem-advanced-hybrid-261247.npz'
        self.m=load_plan_model(path,{'vocabulary':c.TOKENS,'mode':'hybrid'})
        torch.set_num_threads(1)

    def test_exact_original_and_zero_threshold(self):
        c=self.c;a=c.PlanTransformer('hybrid');a.load_state_dict(self.m.state_dict())
        x,_=c.tensors(c.dataset()['test'][:2])
        with torch.no_grad():torch.testing.assert_close(a(x),self.m(x),rtol=0,atol=0)
        self.m.block2.ffn=self.route(self.m.block2.ffn,0)
        with torch.no_grad():
            z=self.m(x);ref=a(x)
        torch.testing.assert_close(z[x!=c.PAD],ref[x!=c.PAD],rtol=1e-6,atol=2e-6)

    def test_causal_routing_and_real_circuit_count(self):
        m=self.m;m.block2.ffn=self.route(m.block2.ffn,1e9)
        x=torch.tensor([[self.c.IDX['task']]*40],dtype=torch.long)
        calls=[]
        h=m.block2.ffn.circuit.register_forward_pre_hook(lambda module,args:calls.append(len(args[0])))
        with torch.no_grad():
            full=m(x);self.assertEqual(calls[-1],4)
            x[:,17:]=self.c.IDX['given'];change=m(x);short=m(x[:,:17])
            torch.testing.assert_close(full[:,:17],change[:,:17],rtol=1e-6,atol=2e-6)
            torch.testing.assert_close(short,change[:,:17],rtol=1e-6,atol=2e-6)
            x[:,17:]=self.c.PAD;m(x);self.assertLess(calls[-1],4)
        h.remove()
        self.assertEqual(m.block2.ffn.last_count,calls[-1])
        x[:,17:]=self.c.IDX['given']
        m.zero_grad();m(x).square().mean().backward()
        self.assertGreater(float(m.block2.ffn.circuit.theta.grad.abs().sum()),0.)

    def test_manifest_and_generate(self):
        from axiom_gtc.stem_geometric_adaptive import load_plan_model,generate_plan,canonicalize_prompt
        p=ROOT/'benchmarks/stem-geometric-adaptive-receipt.json'
        r=json.loads(p.read_bytes())
        for path,h in r['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),h)
        arm=r['arms']['geometry_adaptive_hybrid'];q=ROOT/arm['checkpoint'];cfg=ROOT/arm['config']
        self.assertEqual(hashlib.sha256(q.read_bytes()).hexdigest(),arm['checkpoint_sha256'])
        self.assertEqual(hashlib.sha256(cfg.read_bytes()).hexdigest(),arm['config_sha256'])
        config=json.loads(cfg.read_bytes());m=load_plan_model(q,config)
        self.assertEqual(sum(p.numel() for p in m.parameters()),arm['parameters'])
        row=self.c.dataset()['test'][0];plan=generate_plan(m,row[0],self.c.TOKENS)
        self.assertEqual(plan,row[1])
        # Future-free generation matches the existing batched predictor on the
        # exact same canonical input, not a task/formula lookup.
        expected=self.c.predict(m,[(canonicalize_prompt(row[0]),*row[1:])])[0]
        self.assertEqual(plan,expected)
        self.assertLess(arm['parameters'],r['arms']['frozen_hybrid']['parameters'])
        self.assertLess(arm['test']['generation_circuit']['circuit_rows'],r['arms']['geometry_fixed_hybrid']['test']['generation_circuit']['circuit_rows'])
        with self.assertRaises(ValueError):generate_plan(m,['task','unknown'],self.c.TOKENS)
