"""Typed-buffer admission, exact AVX2 narrow path, wide fallback and transactional ABI."""
import ctypes as C,os,random,unittest
from array import array
from axiom_gtc import NativeEngine,NativeInputLimit,NativeOutputLimit,CSRMatrixI64,SparseTensor

class TypedCSRTests(unittest.TestCase):
    def test_owned_snapshot_and_malformed_buffers(self):
        rows=array('i',[0,2,3]);cols=array('i',[0,2,1]);values=array('q',[-2,5,7])
        m=CSRMatrixI64.from_csr_buffers((2,3),rows,cols,values)
        rows[1]=0;cols[0]=1;values[1]=0
        self.assertEqual(m.to_sparse().entries,(((0,0),-2),((0,2),5),((1,1),7)))
        for rp,ci,v in [([0,2,1],[0,2,1],[-2,5,7]),([0,2,3],[2,2,1],[-2,5,7]),([0,2,3],[-1,2,1],[-2,5,7]),([0,2,3],[0,3,1],[-2,5,7]),([0,2,3],[0,2,1],[-2,0,7]),([0,2,3],[0,2,1],[-2,5,-2**63])]:
            with self.assertRaises(ValueError):CSRMatrixI64.from_csr_buffers((2,3),array('i',rp),array('i',ci),array('q',v))
        with self.assertRaises(ValueError):CSRMatrixI64.from_csr_buffers((2,3),array('i',[0,2,3]),array('i',[0,2,1]),array('d',[1,2,3]))
        with self.assertRaises(ValueError):CSRMatrixI64.from_csr_buffers((2,3),array('i',[0,2,3]),array('i',[0,2,1]),array('Q',[1,2,3]))
        with self.assertRaises(ValueError):CSRMatrixI64.from_csr_buffers((2,3),array('i',[0,2,3]),array('i',[0,2,1]),array('q',[1,2]))

@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library path not configured')
class NativeBufferTests(unittest.TestCase):
    def setUp(self):self.e=NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])
    def csr(self,shape,entries):return CSRMatrixI64.from_sparse(SparseTensor(shape,entries))
    def test_numpy_or_array_writable_readonly_alias_and_limits(self):
        m=self.csr((2,2),[((0,0),2),((0,1),-1),((1,1),3)])
        with self.e.prepare_csr_chain_i64([m]) as p:
            x=array('q',[5,6,2,3]);expected=[8,9,6,9];out=array('q',[99]*4)
            self.assertEqual(p.execute_batch_buffer(x,2),array('q',expected))
            self.assertIs(p.execute_batch_buffer(memoryview(x).toreadonly(),2,out=out),out);self.assertEqual(out.tolist(),expected)
            with self.assertRaises(ValueError):p.execute_batch_buffer(x,2,out=x)
            self.assertEqual(x.tolist(),[5,6,2,3])
            with self.assertRaises(ValueError):p.execute_batch_buffer(x,2,out=memoryview(out).toreadonly())
            with self.assertRaises(ValueError):p.execute_batch_buffer(array('d',[1,2,3,4]),2)
            with self.assertRaises(ValueError):p.execute_batch_buffer(x,2,out=array('q',[9]))
            with self.assertRaises(ValueError):p.execute_batch_buffer(x,2,max_multiplications=1)
            try:import numpy as np
            except ImportError:return
            xn=np.array([[5,6],[2,3]],np.int64);outn=np.full((2,2),99,np.int64)
            self.assertIs(p.execute_batch_buffer(xn,2,out=outn),outn);self.assertEqual(outn.ravel().tolist(),expected)
            with self.assertRaises(ValueError):p.execute_batch_buffer(xn[:,::-1],2)
            with self.assertRaises(ValueError):p.execute_batch_buffer(xn.astype('>i8'),2)
    def test_finite_unsafe_bound_and_transactional_output(self):
        a=self.csr((1,1),[((0,0),2**62)])
        with self.e.prepare_csr_chain_i64([a]) as p:
            out=array('q',[123,456]);x=array('q',[1,4])
            with self.assertRaises(ValueError):p.execute_batch_buffer(x,2,out=out)
            self.assertEqual(out.tolist(),[123,456])
            with self.assertRaises(ValueError):p.execute_batch_buffer(array('q',[1,-2**63]),2,out=out)
            self.assertEqual(out.tolist(),[123,456])
        m=self.csr((2,2),[((0,0),1),((1,1),1)])
        with NativeEngine(os.environ['GTC_NATIVE_LIBRARY'],max_input_bytes=40).prepare_csr_chain_i64([m]) as p:
            with self.assertRaises(NativeInputLimit):p.execute_batch_buffer(array('q',[1]*8),4)
        with NativeEngine(os.environ['GTC_NATIVE_LIBRARY'],max_output_bytes=32).prepare_csr_chain_i64([m]) as p:
            with self.assertRaises(NativeOutputLimit):p.execute_batch_buffer(array('q',[1]*8),4)
    def test_certified_avx2_lanes_projected_and_wide_fallback(self):
        rng=random.Random(274153)
        for coefficient_scale in (1,1000):
            dims=[37,43,29,53];entries=[]
            for m,n in zip(dims,dims[1:]):
                entries.append([((i,j),coefficient_scale*rng.choice((-3,-2,-1,1,2,3))) for i in range(m) for j in range(n) if rng.random()<.30])
            mats=[self.csr((m,n),a) for m,n,a in zip(dims,dims[1:],entries)]
            for lanes in (1,3,4,7,8,16,17,24,32,48,64,96,127,128):
                xv=[[rng.randint(-2,2) for _ in range(lanes)] for _ in range(dims[-1])]
                y=xv
                for i in reversed(range(len(entries))):
                    z=[[0]*lanes for _ in range(dims[i])]
                    for (r,c),v in entries[i]:
                        for k in range(lanes):z[r][k]+=v*y[c][k]
                    y=z
                for projected in (False,True):
                    build=self.e.prepare_projected_csr_chain_i64 if projected else self.e.prepare_csr_chain_i64
                    with build(mats,max_multiplications=10_000_000) as p:
                        x=array('q',(v for q in p.input_coordinates for v in xv[q]))
                        expected=[v for q in p.output_coordinates for v in y[q]]
                        self.assertEqual(p.execute_batch_buffer(x,lanes,max_multiplications=10_000_000).tolist(),expected)
                        self.assertEqual(p.execute_batch(x,lanes,max_multiplications=10_000_000).tolist(),expected)
    def test_direct_native_buffers_checked_snapshot_and_rejection(self):
        rows=array('i',[0,1,2]);cols=array('i',[0,1]);values=array('q',[2,-3])
        desc=((2,2),rows,cols,values)
        with self.e.prepare_csr_chain_buffers_i64([desc]) as p:
            rows[1]=0;cols[0]=1;values[1]=9
            self.assertEqual(p.execute_batch_buffer(array('q',[1,2,3,4]),2).tolist(),[2,4,-9,-12])
        r=array('i',[0,1,2]);c=array('i',[0,1]);v=array('q',[2,-3]);good=((2,2),r,c,v)
        with self.e.prepare_csr_chain_buffers_i64([tuple([good[0]]+[memoryview(x).toreadonly() for x in good[1:]])],projected=True) as p:
            self.assertEqual(p.execute_batch_buffer(array('q',[1,2]),1).tolist(),[2,-6])
        for bad in [((2,2),array('i',[0,2,1]),c,v),((2,2),array('i',[0,2,2]),array('i',[0,0]),v),((2,2),r,array('i',[-1,1]),v),((2,2),r,c,array('q',[0,1])),((2,2),r,c,array('q',[-2**63,1]))]:
            with self.assertRaises(ValueError):self.e.prepare_csr_chain_buffers_i64([bad])
        with self.assertRaises(ValueError):self.e.prepare_csr_chain_buffers_i64([((2,2),r,c,array('d',[1,2]))])
        with self.assertRaises(NativeInputLimit):NativeEngine(os.environ['GTC_NATIVE_LIBRARY'],max_input_bytes=35).prepare_csr_chain_buffers_i64([good])
    def test_bounded_native_scope_restored_and_wide_magnitude(self):
        a=self.csr((1,1),[((0,0),1)])
        with self.e.prepare_csr_chain_i64([a]) as p:
            if p._bounded_batch is None:self.skipTest('older compatible native binary')
            lib=self.e._lib;oldin=lib.gtc_exchange_input_limit(8);oldout=lib.gtc_exchange_output_limit(8)
            try:
                x=array('q',[1]*16);o=array('q',[77]*16)
                self.assertEqual(p.execute_batch_buffer(x,16,out=o).tolist(),[1]*16)
                self.assertEqual(lib.gtc_exchange_input_limit(8),8);self.assertEqual(lib.gtc_exchange_output_limit(8),8)
                x[15]=-2**63;o=array('q',[77]*16)
                with self.assertRaises(ValueError):p.execute_batch_buffer(x,16,out=o)
                self.assertEqual(o.tolist(),[77]*16)
                self.assertEqual(lib.gtc_exchange_input_limit(8),8);self.assertEqual(lib.gtc_exchange_output_limit(8),8)
            finally:lib.gtc_exchange_input_limit(oldin);lib.gtc_exchange_output_limit(oldout)
    def test_bound_batch_reuse_exact_and_close(self):
        a=self.csr((1,1),[((0,0),2)])
        p=self.e.prepare_csr_chain_i64([a]);x=array('q',[1,3]);out=array('q',[99,99]);run=p.bind_batch_buffers(x,2,out)
        self.assertIs(run(),out);self.assertEqual(out.tolist(),[2,6]);x[1]=7
        self.assertIs(run(),out);self.assertEqual(out.tolist(),[2,14]);x[1]=2**62
        with self.assertRaises(ValueError):run()
        self.assertEqual(out.tolist(),[2,14]);p.close()
        with self.assertRaises(ValueError):run()
        with self.e.prepare_csr_chain_i64([a]) as p2:
            with self.assertRaises(ValueError):p2.bind_batch_buffers(x,2,x)
            with self.assertRaises(ValueError):p2.bind_batch_buffers(memoryview(x).toreadonly(),2,out)
            with self.assertRaises(ValueError):p2.bind_batch_buffers(x,2,memoryview(out).toreadonly())
    def test_projected_empty_and_structural_scatter(self):
        a=self.csr((128,128),[((3,7),2),((17,33),-3)])
        b=self.csr((128,128),[((7,11),5),((33,91),2)])
        with self.e.prepare_projected_csr_chain_i64([a,b]) as p:
            self.assertEqual(tuple(p.input_coordinates),(11,91));self.assertEqual(tuple(p.output_coordinates),(3,17))
            self.assertEqual(p.execute_batch_buffer(array('q',[1]*32),16).tolist(),[10]*16+[-6]*16)
        empty=self.csr((128,128),[])
        with self.e.prepare_projected_csr_chain_i64([empty]) as p:
            self.assertEqual(p.execute_batch_buffer(array('q'),16).tolist(),[])

if __name__=='__main__':unittest.main()
