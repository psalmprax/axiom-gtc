"""Opt-in geometry/linear factor correctness and frozen held-out checkpoint replay."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
ROOT=Path(__file__).resolve().parents[1]

@unittest.skipIf(torch is None,'optional CPU PyTorch dependency')
class GeometricTransformerCompressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_exact_full_rank_affine_bilinear_head_kernel_and_causality(self):
        from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
        from axiom_gtc.geometric_transformer_compression import GeometricQKAttention,collect_covariances
        torch.manual_seed(42);m=HybridQuantumTransformer('classical').double();tokens=torch.randint(27,(4,24));cov,_=collect_covariances(m,[tokens]);a=m.block1.attn
        full=GeometricQKAttention(a,8,cov=cov['block1.attn.qkv']);x=torch.randn(4,24,32,dtype=torch.float64)
        q,k,v=a.qkv(x).reshape(4,24,3,4,8).permute(2,0,3,1,4).unbind(0)
        qq=full.q(x).reshape(4,24,4,8).transpose(1,2);kk=full.k(x).reshape(4,24,4,8).transpose(1,2)
        torch.testing.assert_close(q@k.transpose(-1,-2),qq@kk.transpose(-1,-2),atol=1e-10,rtol=0)
        torch.testing.assert_close(a(x),full(x),atol=1e-11,rtol=0)
        low=GeometricQKAttention(a,4,cov=cov['block1.attn.qkv']);changed=x.clone();changed[:,12:]+=2
        torch.testing.assert_close(low(x)[:,:12],low(changed)[:,:12],atol=1e-12,rtol=0)
        y=low(x).square().sum();y.backward();self.assertGreater(float(low.q.weight.grad.norm()),0);self.assertGreater(float(low.k.weight.grad.norm()),0)

    def test_factorized_linear_real_weight_and_gradient(self):
        from axiom_gtc.geometric_transformer_compression import linear_factor
        torch.manual_seed(606);a=torch.nn.Linear(8,12,dtype=torch.float64);x=torch.randn(17,8,dtype=torch.float64);cov=x.T@x/len(x);f=linear_factor(a,4,cov)
        torch.testing.assert_close(f(x),torch.nn.functional.linear(x,f.effective_weight(),f.left.bias),atol=1e-12,rtol=0)
        self.assertEqual(sum(p.numel() for p in f.parameters()),4*(8+12)+12)
        f(x).square().sum().backward();self.assertGreater(float(f.left.weight.grad.norm()),0);self.assertGreater(float(f.right.weight.grad.norm()),0)

    def test_global_rank_budget_and_source_preservation(self):
        from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
        from axiom_gtc.geometric_transformer_compression import allocate,apply_plan,collect_covariances
        torch.manual_seed(41);x=torch.randint(27,(2,24))
        for mode in ('classical','hybrid'):
            m=HybridQuantumTransformer(mode);state={k:v.clone() for k,v in m.state_dict().items()};c,n=collect_covariances(m,[x])
            self.assertTrue(all(v==48 for v in n.values()))
            for method in ('svd','geometry'):
                for target in (.2,.25,.3):
                    p=allocate(m,method,target,c);self.assertEqual(p,allocate(m,method,target,c));compressed=apply_plan(copy.deepcopy(m),p,c)
                    self.assertLessEqual(p['planned_parameters'],int(p['original_parameters']*(1-target)));self.assertEqual(compressed(x).shape,(2,24,27));self.assertEqual(sum(q.numel() for q in compressed.parameters()),p['planned_parameters'])
                    changed=x.clone();changed[:,12:]=(changed[:,12:]+1)%27
                    torch.testing.assert_close(compressed(x)[:,:12],compressed(changed)[:,:12],atol=1e-5,rtol=0)
            for k,v in m.state_dict().items():torch.testing.assert_close(v,state[k],atol=0,rtol=0)

    def test_selected_receipt_validation_only_and_heldout_checkpoint(self):
        spec=importlib.util.spec_from_file_location('geometric_compress_benchmark',ROOT/'benchmarks/geometric_transformer_compression.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
        r=json.loads((ROOT/'benchmarks/geometric-transformer-compression-receipt.json').read_text())
        for p,d in r['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),d)
        parts,meta=b.b.data();self.assertEqual(meta,r['data'])
        for mode,result in r['results'].items():
            self.assertEqual(result['original_checkpoint']['sha256'],b.original_spec(mode)['sha256'])
            for method,group in result['methods'].items():
                candidates=group['candidates'];passed=[i for i,c in enumerate(candidates) if c['validation_gate']]
                i=min(passed,key=lambda i:(candidates[i]['parameters'],candidates[i]['validation']['nll'])) if passed else min(range(len(candidates)),key=lambda i:(candidates[i]['validation']['nll'],candidates[i]['parameters']))
                self.assertEqual(i,group['selected_index']);self.assertGreaterEqual(group['admission']['savings'],.2)
                model=b.load_model(mode,group['selected_checkpoint']);actual=b.b.evaluate(model,parts[-1]);self.assertAlmostEqual(actual['nll'],group['evaluation']['test']['nll'],places=6);self.assertEqual(actual['accuracy'],group['evaluation']['test']['accuracy'])
                self.assertEqual(group['evaluation']['parameter_count'],sum(p.numel() for p in model.parameters()))
                expected=(group['admission']['validation_gate'] and group['admission']['heldout_delta_from_frozen']<=r['gate_max_NLL_delta'] and group['admission']['savings']>=.2)
                self.assertEqual(group['admission']['frozen_quality_gate'],expected)

    def test_padding_is_parameter_preserving_and_causal(self):
        from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
        from axiom_gtc.geometric_transformer_compression import allocate,apply_plan,collect_covariances
        from axiom_gtc.geometric_attention_padding import enable_padded_geometry
        torch.manual_seed(606);x=torch.randint(27,(2,24));model=HybridQuantumTransformer('classical').double();c,_=collect_covariances(model,[x]);p=allocate(model,'geometry',.2,c);a=apply_plan(model,p,c);z=enable_padded_geometry(copy.deepcopy(a))
        self.assertEqual(sum(v.numel() for v in a.parameters()),sum(v.numel() for v in z.parameters()))
        for k,v in a.state_dict().items():torch.testing.assert_close(v,z.state_dict()[k],atol=0,rtol=0)
        torch.testing.assert_close(a(x),z(x),atol=1e-11,rtol=0)
        y=x.clone();y[:,12:]=(y[:,12:]+1)%27;torch.testing.assert_close(z(x)[:,:12],z(y)[:,:12],atol=1e-11,rtol=0)

    def test_extended_and_execution_receipts(self):
        spec=importlib.util.spec_from_file_location('geometric_compress_benchmark',ROOT/'benchmarks/geometric_transformer_compression.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
        primary=ROOT/'benchmarks/geometric-transformer-compression-receipt.json';r=json.loads(primary.read_text());digest=hashlib.sha256(primary.read_bytes()).hexdigest()
        for name in ('geometric-transformer-compression-extended-receipt.json','geometric-attention-padding-receipt.json','geometric-compression-inference-replay.json'):
            q=json.loads((ROOT/'benchmarks'/name).read_text());self.assertEqual(q['initial_receipt_sha256'],digest)
            for path,h in q['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),h)
        e=json.loads((ROOT/'benchmarks/geometric-transformer-compression-extended-receipt.json').read_text());parts,_=b.b.data()
        for method,value in e['results'].items():
            if method!='dense':
                initial=r['results']['classical']['methods'][method]['candidates'][0];self.assertFalse(initial['validation_gate']);self.assertEqual(initial['plan'],value['checkpoint']['plan'])
            model=b.load_model('classical',value['checkpoint']);m=b.b.evaluate(model,parts[-1]);self.assertAlmostEqual(m['nll'],value['evaluation']['test']['nll'],places=6)
        p=json.loads((ROOT/'benchmarks/geometric-attention-padding-receipt.json').read_text())
        for mode,v in p['results'].items():
            self.assertEqual(v['argmax_matches'],v['targets']);self.assertLess(v['max_probability_error'],1e-5);self.assertEqual(v['results']['direct']['parameter_count'],v['results']['padded']['parameter_count'])
        p=json.loads((ROOT/'benchmarks/geometric-compression-inference-replay.json').read_text())
        for mode,v in p['results'].items():
            for method,ev in v.items():
                original=r['results'][mode];expected=original['original_evaluation'] if method=='original' else original['dense_continued']['evaluation'] if method=='dense_continued' else original['methods'][method]['evaluation']
                self.assertAlmostEqual(ev['test']['nll'],expected['test']['nll'],places=6);self.assertEqual(ev['parameter_count'],expected['parameter_count'])

if __name__=='__main__':unittest.main()
