import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np
from axiom_gtc.quantum_next_token import QuantumFeatures,context_features,mps_state_reference,QUBITS,ANGLES,FEATURES

ROOT=Path(__file__).resolve().parents[1]


def dense_oracle(x,theta):
    """Independent explicit 256x256 Kronecker matrices, not vectorized gate indices."""
    d=2**QUBITS;v=np.zeros(d,complex);v[0]=1
    eye=np.eye(2);cx=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],complex)
    def expand(g,q,span):
        return np.kron(np.kron(np.eye(2**q),g),np.eye(2**(QUBITS-q-span)))
    def r(a):return np.array([[np.cos(a/2),-np.sin(a/2)],[np.sin(a/2),np.cos(a/2)]])
    for q in range(QUBITS):v=expand(r(np.pi*x[q]/2),q,1)@v
    for layer in (0,1):
        for q in range(QUBITS):v=expand(r(theta[layer*QUBITS+q]),q,1)@v
        for q in tuple(range(layer%2,7,2))+tuple(range(1-layer%2,7,2)):v=expand(cx,q,2)@v
    z=np.diag([1,-1]);flip=np.array([[0,1],[1,0]]);expect=[]
    for q in range(QUBITS):expect.append(np.vdot(v,expand(z,q,1)@v).real)
    for q in range(QUBITS-1):expect.append(np.vdot(v,expand(np.kron(z,z),q,2)@v).real)
    for q in range(QUBITS):expect.append(np.vdot(v,expand(flip,q,1)@v).real)
    return v,np.array(expect)


class QuantumNextTokenTests(unittest.TestCase):
    def test_explicit_dense_and_actual_GTC_mps(self):
        q=QuantumFeatures();rng=np.random.default_rng(42);x=context_features(rng.integers(0,27,(4,2)));theta=rng.normal(size=ANGLES);s=q.state(x,theta);f=q.features(x,theta)
        for i in range(len(x)):
            v,e=dense_oracle(x[i],theta);m,n,d=mps_state_reference(x[i],theta)
            np.testing.assert_allclose(s[i],v,rtol=0,atol=1e-12);np.testing.assert_allclose(s[i],m,rtol=0,atol=1e-12);np.testing.assert_allclose(f[i],e,rtol=0,atol=1e-12);self.assertLess(d,1e-12)
        np.testing.assert_allclose(np.sum(s*s,axis=1),1,rtol=0,atol=1e-12)

    def test_parameter_shift_vs_finite_difference(self):
        q=QuantumFeatures();rng=np.random.default_rng(451);x=context_features(rng.integers(0,27,(3,2)));t=rng.normal(size=ANGLES);u=rng.normal(size=(3,FEATURES));fd=[]
        for j in range(ANGLES):
            v=t.copy();v[j]+=1e-6;a=q.features(x,v);v[j]-=2e-6;b=q.features(x,v);fd.append(np.sum(u*(a-b))/(2e-6))
        np.testing.assert_allclose(q.shift_gradient(x,t,u),fd,rtol=0,atol=1e-7)

    def test_measurement_noise_and_rejection(self):
        q=QuantumFeatures();x=context_features([[1,2]]);t=np.zeros(ANGLES);a=q.features(x,t);b=q.features(x,t,.1)
        np.testing.assert_allclose(b[:,:8],.8*a[:,:8]);np.testing.assert_allclose(b[:,8:15],.64*a[:,8:15]);np.testing.assert_allclose(b[:,15:],.8*a[:,15:]);np.testing.assert_allclose(q.features(x,t,.5),0)
        for c in ([[27,0]],[[-1,0]],[[1.5,2]],[[1,2,3]]):
            with self.assertRaises(ValueError):context_features(c)
        for n in (-.1,.51,float('nan')):
            with self.assertRaises(ValueError):q.features(x,t,n)
        with self.assertRaises(ValueError):q.state(np.empty((1025,8)),t)
        with self.assertRaises(ValueError):q.state(x,np.zeros(15))

    def test_receipt_identity_and_validation_partition(self):
        r=json.loads((ROOT/'benchmarks/qtoken-alice-receipt.json').read_text())
        for p,d in r['source_sha256'].items():self.assertEqual(hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),d)
        spec=importlib.util.spec_from_file_location('qtoken_bench',ROOT/'benchmarks/quantum_next_token.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        sets,meta=mod.data();self.assertEqual(meta,r['data']);self.assertEqual([int(a[2].sum()) for a in sets],meta['partition_targets']);self.assertEqual(sum(meta['partition_targets']),meta['normalized_chars']-6)
        _,x,y=sets[2];q=r['arms']['quantum'];p=[np.array(a) for a in q['checkpoint']];self.assertEqual(sum(a.size for a in p),664)
        pred=mod.softmax(QuantumFeatures().features(x,p[0])@p[1]+p[2]);actual=mod.metric(pred,y)
        self.assertAlmostEqual(actual['nll'],q['test']['nll'],places=12);self.assertAlmostEqual(actual['accuracy'],q['test']['accuracy'],places=12)
        self.assertLess(r['circuit_check']['max_phase_sensitive_statevector_error'],1e-12)
        second=json.loads((ROOT/'benchmarks/qtoken-alice-second-seed.json').read_text());self.assertEqual(second['first_receipt_sha256'],hashlib.sha256((ROOT/'benchmarks/qtoken-alice-receipt.json').read_bytes()).hexdigest());self.assertEqual(second['source_sha256'],r['source_sha256']);self.assertNotEqual(second['seed'],r['seed'])
        initial=np.random.default_rng(r['seed']).normal(0,.2,ANGLES);self.assertGreater(np.linalg.norm(p[0]-initial),0.01)

if __name__=='__main__':unittest.main()
