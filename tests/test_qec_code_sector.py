"""Dense and physical-Pauli controls for the code-aware virtual execution route."""
import json,unittest
from pathlib import Path
import numpy as np
from axiom_gtc.qec_code_sector import CodeSector,WINNER_BLOCKS
from axiom_gtc.mps import MatrixProductState

H=np.array([[1,1],[1,-1]],complex)/np.sqrt(2);X=np.array([[0,1],[1,0]],complex);Z=np.diag([1,-1]).astype(complex);T=np.diag([1,np.exp(1j*np.pi/4)]).astype(complex)
class CodeSectorTests(unittest.TestCase):
    def direct_dense(self,lengths,state):
        n=sum(lengths);out=np.zeros(1<<n,complex);pos=0;masks=[]
        for m in lengths:masks.append(sum(1<<(n-1-q) for q in range(pos,pos+m)));pos+=m
        for bit in range(1<<len(lengths)):
            i=sum(m for j,m in enumerate(masks) if bit>>j&1);out[i]=(state[0]+(-1)**bit.bit_count()*state[1])*2**(-len(lengths)/2)
        return out
    def test_dense_code_sector_and_frames(self):
        state=np.array([.6,.8j]);lengths=(2,3,3);q=CodeSector(state,lengths=lengths);ref=self.direct_dense(lengths,state)
        def dense_pauli(v,x,z):
            out=np.empty_like(v);n=sum(lengths)
            for i,a in enumerate(v):
                site=int(f'{i:0{n}b}'[::-1],2);j=int(f'{site^x:0{n}b}'[::-1],2);out[j]=a*(-1)**((site&z).bit_count()%2)
            return out
        for x,z in [(0,0),(7,3),(1,1),(255,255),(4,16)]:
            q.pauli(x,z);ref=dense_pauli(ref,x,z)
            np.testing.assert_allclose(q.materialize().statevector(),ref,atol=1e-12)
            np.testing.assert_allclose([q.amplitude(i) for i in range(len(ref))],ref,atol=1e-12)
    def test_residual_logical_not_erased(self):
        # Both zero-syndrome logical witnesses must update the encoded amplitudes.
        state=np.array([.6,.8j]);q=CodeSector(state,lengths=(3,3,3));x=0b111;z=(1<<0)|(1<<3)|(1<<6)
        q.pauli(x,z);before=q.materialize().statevector();self.assertEqual(sum(q.syndrome()[0]+q.syndrome()[1]),0);q.correct()
        np.testing.assert_allclose(q.materialize().statevector(),before,atol=1e-12)
        np.testing.assert_allclose(q.state,Z@X@state,atol=1e-12)
    def test_correctable_patterns(self):
        state=np.array([.6,.8j]);n=9
        for x,z in [(1<<i,0) for i in range(n)]+[(0,1<<i) for i in range(n)]+[(1<<i,1<<i) for i in range(n)]:
            q=CodeSector(state,lengths=(3,3,3));q.pauli(x,z);q.correct()
            self.assertAlmostEqual(abs(np.vdot(state,q.state))**2,1.0,places=12)
    def test_input_and_domain_rejections(self):
        for state in [(1,1),(float('nan'),0),(1,0,0)]:
            with self.assertRaises(ValueError):CodeSector(state)
        q=CodeSector();self.assertEqual(q.n,64);self.assertEqual(q.lengths,WINNER_BLOCKS)
        with self.assertRaises(ValueError):q.pauli(1<<64,0)
        with self.assertRaises(ValueError):q.logical(np.zeros((2,2)))
        q.pauli(1)
        with self.assertRaises(ValueError):q.logical(H)
        with self.assertRaises(ValueError):q.amplitude(-1)
        with self.assertRaises(ValueError):q.correction(((0,),()))
        with self.assertRaises(ValueError):q.materialize().statevector()
        with self.assertRaises(ValueError):CodeSector(lengths=(2,63))
    def test_64qubit_actual_tensor_amplitudes(self):
        q=CodeSector(np.array([.6,.8j]));m=q.materialize()
        self.assertAlmostEqual(m.norm_squared(),1.,places=12)
        self.assertEqual(m.stored_amplitudes,1424)
        self.assertLessEqual(m.max_actual_bond,4)
        # Compare every possible supported computational basis state and off-support controls.
        def tensor_amp(index):
            v=np.ones(1,complex)
            for i,c in enumerate(m._cores):v=v@c[:,(index>>(63-i))&1,:]
            return v[0]
        for bits in range(1<<len(q.lengths)):
            site=sum(mask for j,mask in enumerate(q.block_masks) if bits>>j&1);index=int(f'{site:064b}'[::-1],2)
            self.assertAlmostEqual(abs(q.amplitude(index)-tensor_amp(index)),0,places=12)
        for index in (1,2,7,0x1234):
            self.assertEqual(q.amplitude(index),0)
            self.assertEqual(tensor_amp(index),0)
    def test_materialized_state_can_resume_generic_mps(self):
        q=CodeSector(np.array([.6,.8j]),lengths=(2,3));ref=self.direct_dense(q.lengths,q.state)
        m=q.materialize();m.one(0,H)
        expected=(H@ref.reshape(2,-1)).reshape(-1)
        np.testing.assert_allclose(m.statevector(),expected,atol=1e-12)
    def test_receipt(self):
        d=json.loads((Path(__file__).parents[1]/'benchmarks/qec-code-sector-benchmark.json').read_text())
        self.assertEqual(d['physical_data_qubits'],64)
        self.assertEqual(d['matched_qec_rounds']['syndromes_matched'],24)
        self.assertLess(d['matched_qec_rounds']['max_phase_sensitive_overlap_error'],2e-9)
        self.assertEqual(d['matched_qec_rounds']['compact_logical_coefficients'],2)
        self.assertEqual(d['logical_gate_panel']['abstract_logical_steps'],256)
        self.assertEqual(d['repeats'],3)
        for a in d['repeat_trials']['trajectories']:self.assertEqual(a['syndromes_matched'],24);self.assertLess(a['max_phase_sensitive_overlap_error'],2e-9)
if __name__=='__main__':unittest.main()
