"""Opt-in causal and differentiable-circuit checks (requires CPU PyTorch)."""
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


@unittest.skipIf(torch is None,'optional PyTorch CPU dependency')
class HybridQuantumTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_circuit_state_features_and_joint_gradients(self):
        from axiom_gtc.hybrid_quantum_transformer import TorchQuantumFeatures
        from axiom_gtc.quantum_next_token import QuantumFeatures,mps_state_reference
        from axiom_gtc.quantum_feature_adjoint import AdjointQuantumFeatures
        torch.manual_seed(42);c=TorchQuantumFeatures().double();x=torch.randn(4,8,dtype=torch.float64,requires_grad=True);u=torch.randn(4,23,dtype=torch.float64)
        q=QuantumFeatures();xn=x.detach().numpy();theta=c.theta.detach().numpy().copy();actual=c(x)
        np.testing.assert_allclose(actual.detach().numpy(),q.features(xn,theta),rtol=0,atol=1e-12)
        states=c.state(x).detach().numpy()
        for i in range(len(xn)):
            v,_,discard=mps_state_reference(xn[i],theta);np.testing.assert_allclose(states[i],v,rtol=0,atol=1e-12);self.assertLess(discard,1e-12)
        (actual*u).sum().backward();np.testing.assert_allclose(c.theta.grad.numpy(),AdjointQuantumFeatures().shift_gradient(xn,theta,u.numpy()),rtol=0,atol=1e-12)
        dx=[]
        for i in range(len(xn)):
            row=[]
            for j in range(8):
                p=xn.copy();p[i,j]+=1e-6;a=q.features(p,theta);p[i,j]-=2e-6;b=q.features(p,theta);row.append(float(np.sum((a-b)*u.numpy())/2e-6))
            dx.append(row)
        np.testing.assert_allclose(x.grad.numpy(),dx,rtol=0,atol=1e-7)

    def test_causal_future_invariance_and_real_gradient_flow(self):
        from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer,CONTEXT,VOCAB
        for mode in ('classical','hybrid'):
            torch.manual_seed(451);net=HybridQuantumTransformer(mode).double();x=torch.randint(0,VOCAB,(2,CONTEXT));changed=x.clone();changed[:,12:]=(changed[:,12:]+1)%VOCAB
            a=net(x);b=net(changed);torch.testing.assert_close(a[:,:12],b[:,:12],rtol=0,atol=1e-12)
            self.assertGreater(float(torch.max(torch.abs(a[:,12:]-b[:,12:])).detach()),1e-6)
            self.assertEqual(net(x).shape,(2,CONTEXT,VOCAB));self.assertEqual(sum(p.numel() for p in net.parameters()),16555 if mode=='classical' else 16531)
            loss=torch.nn.functional.cross_entropy(a.reshape(-1,VOCAB),changed.reshape(-1));loss.backward()
            self.assertGreater(float(net.token.weight.grad.norm()),0);self.assertGreater(float(net.block1.attn.qkv.weight.grad.norm()),0);self.assertGreater(float(net.block2.attn.qkv.weight.grad.norm()),0)
            if mode=='hybrid':
                self.assertGreater(float(net.block2.ffn.input.weight.grad.norm()),0);self.assertGreater(float(net.block2.ffn.circuit.theta.grad.norm()),0);self.assertGreater(float(net.block2.ffn.output.weight.grad.norm()),0)

    def test_matched_common_initialization(self):
        from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
        torch.manual_seed(123);a=HybridQuantumTransformer('classical').state_dict();torch.manual_seed(123);b=HybridQuantumTransformer('hybrid').state_dict()
        names=[k for k in a if not k.startswith('block2.ffn.')];self.assertTrue(names)
        for k in names:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)

    def test_dataset_splits_causality_and_checkpoint_reconstruction(self):
        from axiom_gtc.hybrid_quantum_transformer import HybridQuantumTransformer
        spec=importlib.util.spec_from_file_location('hybrid_transformer_bench',ROOT/'benchmarks/hybrid_quantum_transformer.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
        r=json.loads((ROOT/'benchmarks/hybrid-quantum-transformer-receipt.json').read_text())
        for p,d in r['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),d)
        parts,meta=b.data();self.assertEqual(meta,r['data']);self.assertEqual(meta['partition_targets'],[94845,20323,20324])
        for part in parts:
            x,y,m=b.blocks(part);np.testing.assert_array_equal(x[m],part[:-1]);np.testing.assert_array_equal(y[m],part[1:]);self.assertEqual(int(m.sum()),len(part)-1)
        self.assertEqual(r['arms']['classical']['matched_batch_start_sha256'],r['arms']['hybrid']['matched_batch_start_sha256'])
        second=json.loads((ROOT/'benchmarks/hybrid-quantum-transformer-second-seed.json').read_text());self.assertNotEqual(second['seed'],r['seed']);self.assertEqual(second['source_sha256'],r['source_sha256']);self.assertEqual(second['initial_receipt_sha256'],hashlib.sha256((ROOT/'benchmarks/hybrid-quantum-transformer-receipt.json').read_bytes()).hexdigest());self.assertEqual(second['arms']['classical']['matched_batch_start_sha256'],second['arms']['hybrid']['matched_batch_start_sha256'])
        for mode,run in [('hybrid','matched'),('classical','matched'),('classical','wall_matched')]:
            cp=r['arms'][mode][run]['checkpoint'];p=ROOT/cp['path'];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),cp['sha256'])
            with np.load(p,allow_pickle=False) as data:state={k:torch.from_numpy(data[k]) for k in data.files}
            net=HybridQuantumTransformer(mode);net.load_state_dict(state);got=b.evaluate(net,parts[-1]);self.assertAlmostEqual(got['nll'],r['arms'][mode][run]['test']['nll'],places=6);self.assertEqual(got['accuracy'],r['arms'][mode][run]['test']['accuracy'])

if __name__=='__main__':unittest.main()
