import ctypes as C
import os
from random import Random
import unittest

from axiom_gtc import NativeEngine, prepare_binary_dot_operand, prepare_compact_dot_operand
from axiom_gtc.native import NativeInputLimit, NativeOutputLimit


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library not configured')
class ScalarMultiplyTests(unittest.TestCase):
    def setUp(self):
        self.lib = os.environ['GTC_NATIVE_LIBRARY']
        self.engine = NativeEngine(self.lib)

    def test_exact_signed_products_and_large_widths(self):
        rng = Random(78341)
        for width in (1, 31, 64, 128, 256, 511, 1024, 2048, 2049,
                      4096, 16384, 65536, 1048576):
            a = (1 << (width-1)) | rng.getrandbits(width-1)
            b = (1 << (width-1)) | rng.getrandbits(width-1)
            for x,y in ((a,b),(-a,b),(a,-b),(-a,-b),(0,b),(a,0),(a,1)):
                self.assertEqual(self.engine.multiply_integer(x,y),x*y)
        for a,b in ((1,1),(3,3),(4,7),(15,17),(2**1000,3),
                    (2**64-1,2**64-1),(2**64-1,2**64),(2**63,2**63)):
            self.assertEqual(self.engine.multiply_integer(a,b,max_bits=(a*b).bit_length()),a*b)
            if (a*b).bit_length()>1:
                with self.assertRaises(ValueError):
                    self.engine.multiply_integer(a,b,max_bits=(a*b).bit_length()-1)

    def test_budget_and_types(self):
        for v in (0,-1,2**24+1):
            with self.assertRaises(ValueError):
                self.engine.multiply_integer(1,1,max_bits=v)
        for v in (True,1.0,'1'):
            with self.assertRaises(TypeError):
                self.engine.multiply_integer(v,1)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=3).multiply_integer(2,3)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).multiply_integer(2,3)
        self.assertEqual(NativeEngine(self.lib,max_output_bytes=1).multiply_integer(0,3),0)

    def test_native_malformed_and_atomic_failure(self):
        fn=self.engine._mul_integer
        out=C.create_string_buffer(b'\x11'*8,8)
        for a,b,bits,cap,expected in (
                (b'\x02\x01',b'\x00\x01',8,8,1),
                (b'\x01',b'\x00\x01',8,8,1),
                (b'\x00\x00',b'\x00\x01',8,8,1),
                (b'\x00\x03',b'\x00\x03',3,8,1),
                (b'\x00\x03',b'\x00\x03',8,1,4)):
            written=C.c_size_t(999)
            self.assertEqual(fn(a,len(a),b,len(b),bits,out,cap,C.byref(written)),expected)
            self.assertEqual(written.value,0)
            self.assertEqual(out.raw,b'\x11'*8)

    def test_singleton_dot_preserves_exact_bound(self):
        for prepare,fn in ((prepare_binary_dot_operand,self.engine.dot_binary),
                           (prepare_compact_dot_operand,self.engine.dot_compact)):
            for a,b in ((0,-7),(-7,0),(-7,-8),(1<<4095,1),((1<<2048)-1,(1<<2048)-1)):
                self.assertEqual(fn(prepare((a,)),prepare((b,))),a*b)
            with self.assertRaises(ValueError):
                fn(prepare((1<<2048,)),prepare((1<<2048,)))

    def test_prepared_reuse_lifecycle_and_budgets(self):
        import copy
        rng=Random(71832)
        for width in (1,64,2048,4096,65536,1048576):
            a=-(1<<(width-1))
            b=(1<<(width-1))|rng.getrandbits(width-1)
            with self.engine.prepare_integer(a) as x, self.engine.prepare_integer(b) as y:
                self.assertEqual(self.engine.multiply_prepared_integer(x,y),a*b)
                self.assertEqual(x.multiply(x),a*a)
                self.assertEqual(y.multiply(x),a*b)
                with self.assertRaises(TypeError):copy.copy(x)
                with self.assertRaises(ValueError):
                    x.multiply(y,max_bits=(a*b).bit_length()-1)
            x.close()
            with self.assertRaises(ValueError):x.multiply(y)
        with self.engine.prepare_integer(0) as zero, self.engine.prepare_integer(-3) as neg:
            self.assertEqual(zero.multiply(neg),0)
            other=NativeEngine(self.lib)
            with other.prepare_integer(2) as foreign:
                with self.assertRaises(ValueError):neg.multiply(foreign)
                with self.assertRaises(ValueError):other.multiply_prepared_integer(zero,neg)
        small=NativeEngine(self.lib,max_input_bytes=3)
        with small.prepare_integer(2) as x,small.prepare_integer(3) as y:
            with self.assertRaises(NativeInputLimit):x.multiply(y)
        small=NativeEngine(self.lib,max_output_bytes=1)
        with small.prepare_integer(2) as x,small.prepare_integer(3) as y:
            with self.assertRaises(NativeOutputLimit):x.multiply(y)

    def test_stack_limb_and_square_boundaries(self):
        rng=Random(92173)
        for width in (63,64,65,127,128,129,255,256,257,511,512,513,1024,2048,2049,4096,65536):
            for _ in range(3):
                a=(1<<(width-1))|rng.getrandbits(width-1)
                b=(1<<(width-1))|rng.getrandbits(width-1)
                for x,y in ((a,b),(-a,b),(a,-a),(a,a),(a,1),(a,-1),(a,0),(a,b>>max(0,width//2))):
                    z=x*y
                    limit=max(1,x.bit_length(),y.bit_length(),z.bit_length())
                    self.assertEqual(self.engine.multiply_integer(x,y,max_bits=limit),z)
                    if limit>1:
                        with self.assertRaises(ValueError):
                            self.engine.multiply_integer(x,y,max_bits=limit-1)
                    cap=1+(z.bit_length()+7)//8
                    if cap>1:
                        constrained=NativeEngine(self.lib,max_output_bytes=cap-1)
                        with self.assertRaises(NativeOutputLimit):
                            constrained.multiply_integer(x,y,max_bits=limit)

    def test_explicit_transport_limits_restore_ambient_state(self):
        lib=self.engine._lib
        names=('input','output','candidate','state')
        functions=[getattr(lib,'gtc_exchange_'+name+'_limit') for name in names]
        old=[fn(17) for fn in functions]
        try:
            self.assertEqual(self.engine.multiply_integer(3,-3),-9)
            limited=self.engine._mul_integer_limited
            raw=b'\x00\x03'
            for ib,ob,expected in ((4,2,0),(3,2,5),(4,1,4),(0,2,1)):
                out=C.create_string_buffer(b'\x11'*8,8)
                written=C.c_size_t(999)
                self.assertEqual(limited(raw,2,raw,2,8,ib,ob,out,8,C.byref(written)),expected)
                if expected:
                    self.assertEqual(written.value,0)
                    self.assertEqual(out.raw,b'\x11'*8)
                else:
                    self.assertEqual(out.raw[:written.value],b'\x00\x09')
                self.assertEqual([fn(17) for fn in functions],[17]*4)
            with self.engine.prepare_integer(-3) as a,self.engine.prepare_integer(5) as b:
                self.assertEqual(a.multiply(b),-15)
            self.assertEqual([fn(17) for fn in functions],[17]*4)
            # Old optional ABI path still works without planner changes.
            self.engine._mul_integer_limited=None
            self.assertEqual(self.engine.multiply_integer(7,7),49)
            self.assertEqual([fn(17) for fn in functions],[17]*4)
        finally:
            for fn,previous in zip(functions,old):
                fn(previous)

    def test_adaptive_scalar_same_budgets(self):
        rng=Random(58291)
        for width in (1,64,128,512,1024,1025,2048,4096,65536):
            a=(1<<(width-1))|rng.getrandbits(width-1)
            b=-((1<<(width-1))|rng.getrandbits(width-1))
            for x,y in ((a,b),(a,a),(0,b),(a,1)):
                bits=max(1,x.bit_length(),y.bit_length(),(x*y).bit_length())
                for threshold in (0,1024,2**24):
                    self.assertEqual(self.engine.multiply_integer_adaptive(x,y,
                        python_max_bits=threshold,max_bits=bits),x*y)
                    if bits>1:
                        with self.assertRaises(ValueError):
                            self.engine.multiply_integer_adaptive(x,y,
                                python_max_bits=threshold,max_bits=bits-1)
        for threshold in (0,1024):
            with self.assertRaises(NativeInputLimit):
                NativeEngine(self.lib,max_input_bytes=3).multiply_integer_adaptive(3,3,python_max_bits=threshold)
            with self.assertRaises(NativeOutputLimit):
                NativeEngine(self.lib,max_output_bytes=1).multiply_integer_adaptive(3,3,python_max_bits=threshold)
        with self.assertRaises(ValueError):
            self.engine.multiply_integer_adaptive(1,1,python_max_bits=-1)
        with self.assertRaises(TypeError):
            self.engine.multiply_integer_adaptive(True,1,python_max_bits=1024)

    def test_native_product_tree_exactness_and_limits(self):
        from math import prod
        rng=Random(38491)
        cases=[[],[1],[-1],[0],[2,-3,7],[1<<4000,0,1<<4000],
               [1]*100000,[3]*1024]
        for n in (7,8,9,16,17,64,127,128):
            for width in (1,32,64,65,256,1024):
                cases.append([rng.randrange(-(1<<width),1<<width) for _ in range(n)])
        for values in cases:
            expected=prod(values)
            bits=max([1,expected.bit_length(),*(x.bit_length() for x in values)])
            self.assertEqual(self.engine.product_integers(iter(values),max_bits=bits),expected)
            if bits>1:
                with self.assertRaises(ValueError):
                    self.engine.product_integers(values,max_bits=bits-1)
            if values:
                with self.assertRaises(ValueError):
                    self.engine.product_integers(values,max_factors=len(values)-1)
        for values in ([0,True],[0,2.0],[0,'3']):
            with self.assertRaises(TypeError):
                self.engine.product_integers(values)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=3).product_integers([2,3])
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).product_integers([])
        self.assertEqual(NativeEngine(self.lib,max_output_bytes=1).product_integers([5,0]),0)
        with self.assertRaises(ValueError):
            self.engine.product_integers([0,1<<80],max_bits=80)

    def test_native_product_malformed_atomic_and_tls(self):
        lib=self.engine._lib
        fn=self.engine._product_integers
        exchange=[lib.gtc_exchange_input_limit,lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            for values,bits,ib,ob,status in (
                ([b'\x00',b'\x01'],8,8,8,1),
                ([b'\x00',b'\x02\x01'],8,8,8,1),
                ([b'\x00',b'\x00\x00'],8,8,8,1),
                ([b'\x00',b'\x00\x80'],7,8,8,1),
                ([b'\x00\x03',b'\x00\x03'],3,8,8,1),
                ([b'\x00\x03',b'\x00\x03'],4,3,8,5),
                ([b'\x00\x03',b'\x00\x03'],4,8,1,4)):
                n=len(values)
                out=C.create_string_buffer(b'\x11'*8,8)
                written=C.c_size_t(999)
                actual=fn((C.c_char_p*n)(*values),(C.c_size_t*n)(*map(len,values)),
                          n,bits,ib,ob,out,8,C.byref(written))
                self.assertEqual(actual,status)
                self.assertEqual(written.value,0)
                self.assertEqual(out.raw,b'\x11'*8)
                self.assertEqual([f(17) for f in exchange],[17,17])
            self.assertEqual(self.engine.product_integers([2,3,4]),24)
            self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_weighted_and_parallel_product(self):
        from math import prod
        from concurrent.futures import ThreadPoolExecutor
        rng=Random(73921)
        cases=[[1]*95+[-1]*3+[3,5],[(1<<64)-1]*17,
               [3]*2048,[1]*1024+[1<<4096],[-1]*99,
               [rng.getrandbits(256)|(1<<255) for _ in range(2048)],
               [rng.getrandbits(32)|(1<<31) for _ in range(1024)]+
               [rng.getrandbits(1024)|(1<<1023) for _ in range(128)]]
        for values in cases:
            expected=prod(values)
            bits=max([1,expected.bit_length(),*(x.bit_length() for x in values)])
            for workers in (1,2,3,4):
                self.assertEqual(self.engine.product_integers(values,max_bits=bits,workers=workers),expected)
                if bits>1:
                    with self.assertRaises(ValueError):
                        self.engine.product_integers(values,max_bits=bits-1,workers=workers)
        for workers in (0,5,-1):
            with self.assertRaises(ValueError):
                self.engine.product_integers([2,3],workers=workers)
        with self.assertRaises(TypeError):
            self.engine.product_integers([2,3],workers=True)
        for workers in (2,4):
            with self.assertRaises(NativeInputLimit):
                NativeEngine(self.lib,max_input_bytes=3).product_integers([2,3],workers=workers)
            with self.assertRaises(NativeOutputLimit):
                NativeEngine(self.lib,max_output_bytes=1).product_integers([2,3],workers=workers)
            with self.assertRaises(TypeError):
                self.engine.product_integers([0,True],workers=workers)
        # Two caller threads, independent results and limit scopes.
        values=cases[-2]
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(self.engine.product_integers,values,workers=2) for _ in range(2)]
            for job in jobs:
                self.assertEqual(job.result(),prod(values))
        self.engine._product_integers_parallel=None
        self.assertEqual(self.engine.product_integers([2,3]),6)
        with self.assertRaises(NotImplementedError):
            self.engine.product_integers([2,3],workers=2)

    def test_parallel_native_invalid_workers_atomic(self):
        fn=self.engine._product_integers_parallel
        raw=(C.c_char_p*2)(b'\x00\x03',b'\x00\x03')
        sizes=(C.c_size_t*2)(2,2)
        for workers,ib,ob,status in ((0,8,8,1),(5,8,8,1),(2,3,8,5),(2,8,1,4)):
            out=C.create_string_buffer(b'\x11'*8,8)
            written=C.c_size_t(999)
            self.assertEqual(fn(raw,sizes,2,8,ib,ob,workers,out,8,C.byref(written)),status)
            self.assertEqual(written.value,0)
            self.assertEqual(out.raw,b'\x11'*8)

    def test_packed_i64_product_and_reuse(self):
        from array import array
        from math import prod
        import struct
        rng=Random(921487)
        cases=[[],[0],[-1],[1],[-(1<<63),(1<<63)-1],[0,-(1<<63)],
               [1]*100000,[-1]*99,[3]*8192,[2,3,-7,11]]
        for n in (15,16,17,127,128,1024):
            cases.append([rng.randrange(-(1<<63),1<<63) for _ in range(n)])
        for values in cases:
            expected=prod(values)
            bits=max([1,expected.bit_length(),*(x.bit_length() for x in values)])
            raw=self.engine.prepare_product_i64(values)
            self.assertEqual(raw,b''.join(struct.pack('<q',v) for v in values))
            self.assertEqual(self.engine.product_i64(raw,max_bits=bits),expected)
            self.assertEqual(self.engine.product_i64(array('q',values),max_bits=bits),expected)
            self.assertEqual(self.engine.product_i64(iter(values),max_bits=bits),expected)
            if bits>1:
                with self.assertRaises(ValueError):
                    self.engine.product_i64(raw,max_bits=bits-1)
        for values in ([True],[1.0],[0,'2'],array('I',[1])):
            with self.assertRaises(TypeError):
                self.engine.product_i64(values)
        for values in ([1<<63],[-(1<<63)-1],b'123'):
            with self.assertRaises(ValueError):
                self.engine.product_i64(values)
        with self.assertRaises(ValueError):
            self.engine.product_i64([1,2],max_factors=1)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=15).product_i64([2,3])
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=15).product_i64(struct.pack('<qq',2,3))
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).product_i64([2,3])
        self.assertEqual(NativeEngine(self.lib,max_output_bytes=1).product_i64([2,0]),0)
        with self.assertRaises(ValueError):
            self.engine.product_i64([0,-(1<<63)],max_bits=63)

    def test_packed_i64_native_atomic_limits(self):
        import struct
        fn=self.engine._product_i64
        raw=struct.pack('<qq',3,3)
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            for n,length,bits,ib,ob,status in ((1,16,8,16,8,1),(2,15,8,16,8,1),
                  (2,16,3,16,8,1),(2,16,4,15,8,5),(2,16,4,16,1,4)):
                out=C.create_string_buffer(b'\x11'*8,8)
                written=C.c_size_t(999)
                self.assertEqual(fn(raw,length,n,bits,ib,ob,out,8,C.byref(written)),status)
                self.assertEqual(written.value,0)
                self.assertEqual(out.raw,b'\x11'*8)
                self.assertEqual([f(17) for f in exchange],[17,17])
            self.assertEqual(self.engine.product_i64(raw),9)
            self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_packed_arbitrary_width_reuse_and_limits(self):
        from axiom_gtc import PackedIntegerProduct
        from math import prod
        rng=Random(741924)
        cases=[[],[0],[-1],[1],[2,3,-4],[0,1<<4096],[-1]*128,
               [rng.getrandbits(256)|(1<<255) for _ in range(1024)]]
        for n in (7,8,9,64,127):
            cases.append([rng.randrange(-(1<<1024),1<<1024) for _ in range(n)])
        for values in cases:
            expected=prod(values)
            bits=max([1,expected.bit_length(),*(x.bit_length() for x in values)])
            prepared=self.engine.prepare_product_packed(iter(values))
            self.assertIsInstance(prepared,PackedIntegerProduct)
            for workers in (1,2,4):
                self.assertEqual(self.engine.product_packed(prepared,max_bits=bits,workers=workers),expected)
            if bits>1:
                with self.assertRaises(ValueError):
                    self.engine.product_packed(prepared,max_bits=bits-1)
        for v in ([True],[0,'2'],[1.0]):
            with self.assertRaises(TypeError):
                self.engine.prepare_product_packed(v)
        with self.assertRaises(ValueError):
            self.engine.prepare_product_packed([1,2],max_factors=1)
        with self.assertRaises(ValueError):
            self.engine.product_packed(self.engine.prepare_product_packed([1,2]),max_factors=1)
        with self.assertRaises(ValueError):
            self.engine.product_packed(self.engine.prepare_product_packed([2]),workers=5)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=11).prepare_product_packed([2,3])
        raw=self.engine.prepare_product_packed([2,3])
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=11).product_packed(raw)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).product_packed(raw)
        self.assertEqual(NativeEngine(self.lib,max_output_bytes=1).product_packed(
            self.engine.prepare_product_packed([0,5])),0)
        for raw in (b'\x00\x00\x00\x00\x00',b'\x02\x00\x00\x00\x00',
                    b'\x01\x00\x00\x00\x01',b'\x01\x00\x00\x00\x00\x00',
                    b'\x02\x00\x00\x00\x00\x00'):
            with self.assertRaises(ValueError):
                self.engine.product_packed(PackedIntegerProduct(raw,1))

    def test_framed_product_native_atomic_limits(self):
        fn=self.engine._product_packed
        raw=self.engine.prepare_product_packed([3,3]).payload
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            for p,n,bits,ib,ob,workers,status in (
                (raw,1,8,64,64,1,1),(raw[:-1],2,8,64,64,1,1),
                (raw,2,3,64,64,1,1),(raw,2,8,11,64,1,5),
                (raw,2,8,64,1,2,4),(raw,2,8,64,64,5,1),
                (b'\x01\x00\x00\x00\x00\x01\x00\x00\x00\x01',2,8,64,64,1,1)):
                out=C.create_string_buffer(b'\x11'*8,8)
                written=C.c_size_t(999)
                self.assertEqual(fn(p,len(p),n,bits,ib,ob,workers,out,8,C.byref(written)),status)
                self.assertEqual(written.value,0)
                self.assertEqual(out.raw,b'\x11'*8)
                self.assertEqual([f(17) for f in exchange],[17,17])
            self.assertEqual(self.engine.product_packed(self.engine.prepare_product_packed([3,3])),9)
            self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_i64_workspace_lifecycle_and_differential(self):
        import copy
        import struct
        from array import array
        from math import prod
        from concurrent.futures import ThreadPoolExecutor
        from axiom_gtc import IntegerProductWorkspace
        rng=Random(82671)
        cases=[[],[1],[-1],[0],[-(1<<63)],[-(1<<63),-(1<<63)],
               [0,-(1<<63)],[3]*8192,[2]*100000,[-1]*100000,
               [1<<rng.randrange(63) for _ in range(1024)],
               [rng.randrange(-(1<<63),1<<63) for _ in range(257)]]
        with self.engine.product_i64_workspace(max_bits=2**24) as ws:
            self.assertIsInstance(ws,IntegerProductWorkspace)
            for values in cases:
                expected=prod(values)
                bits=max([1,expected.bit_length(),*(v.bit_length() for v in values)])
                raw=self.engine.prepare_product_i64(values)
                self.assertEqual(ws.product(raw,max_bits=bits),expected)
                self.assertEqual(ws.product(array('q',values),max_bits=bits),expected)
                if bits>1:
                    with self.assertRaises(ValueError):
                        ws.product(raw,max_bits=bits-1)
                self.assertEqual(ws.product([2,-3]),-6)
            with self.assertRaises(TypeError):copy.copy(ws)
            with self.assertRaises(TypeError):copy.deepcopy(ws)
            with self.assertRaises(ValueError):ws.product(b'123')
            with self.assertRaises(TypeError):ws.product([0,True])
            # Repeated different inputs from two Python callers, serialized
            # by workspace lock; compare all results independently.
            samples=[[3]*128,[-7]*129,[0,5],[2]*1024]*4
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(ws.product,samples)),[prod(v) for v in samples])
        ws.close()
        with self.assertRaises(ValueError):ws.product([2])
        with self.assertRaises(ValueError):ws.__enter__()
        with self.engine.product_i64_workspace(max_bits=8,max_factors=2) as small:
            with self.assertRaises(ValueError):small.product([3,3,3])
            with self.assertRaises(ValueError):small.product([3,3],max_bits=9)
            with self.assertRaises(ValueError):small.product([0,256])
            self.assertEqual(small.product(struct.pack('<qq',3,3)),9)
        with NativeEngine(self.lib,max_input_bytes=15).product_i64_workspace() as ws:
            with self.assertRaises(NativeInputLimit):ws.product([2,3])
        with NativeEngine(self.lib,max_output_bytes=1).product_i64_workspace() as ws:
            with self.assertRaises(NativeOutputLimit):ws.product([2,3])
            self.assertEqual(ws.product([0,3]),0)
        for bits in (0,-1,2**24+1):
            with self.assertRaises(ValueError):self.engine.product_i64_workspace(max_bits=bits)
        with self.assertRaises(ValueError):self.engine.product_i64_workspace(max_factors=100001)

    def test_i64_workspace_native_atomic_and_tls(self):
        import struct
        raw=struct.pack('<qq',3,3)
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            with self.engine.product_i64_workspace(max_bits=8,max_factors=2) as ws:
                for n,length,bits,ib,ob,status in (
                    (1,16,8,16,8,1),(2,15,8,16,8,1),(2,16,9,16,8,1),
                    (2,16,3,16,8,1),(2,16,4,15,8,5),(2,16,4,16,1,4)):
                    out=C.create_string_buffer(b'\x11'*8,8)
                    written=C.c_size_t(999)
                    self.assertEqual(ws._execute(ws._handle,raw,length,n,bits,ib,ob,
                                                 out,8,C.byref(written)),status)
                    self.assertEqual(written.value,0)
                    self.assertEqual(out.raw,b'\x11'*8)
                    self.assertEqual([f(17) for f in exchange],[17,17])
                self.assertEqual(ws.product(raw),9)
                self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_wide_product_workspace_reuse_and_limits(self):
        from axiom_gtc import WideIntegerProductWorkspace, PackedIntegerProduct
        from concurrent.futures import ThreadPoolExecutor
        from math import prod
        import copy
        rng=Random(93811)
        cases=[[],[0],[1],[-1],[0,-(1<<4000)],[-1]*100000,
               [1<<10000]*16,[2**4095]*128,[2**1000*3]*128,
               [rng.getrandbits(256)<<rng.randrange(256) for _ in range(128)]]
        for n in (7,8,9,16,17,127):
            cases.append([rng.randrange(-(1<<1024),1<<1024) for _ in range(n)])
        with self.engine.product_packed_workspace(max_bits=2**24) as ws:
            self.assertIsInstance(ws,WideIntegerProductWorkspace)
            for vals in cases:
                z=prod(vals)
                bits=max([1,z.bit_length(),*(v.bit_length() for v in vals)])
                p=self.engine.prepare_product_packed(vals)
                self.assertEqual(ws.product(p,max_bits=bits),z)
                if bits>1:
                    with self.assertRaises(ValueError):ws.product(p,max_bits=bits-1)
                self.assertEqual(ws.product(self.engine.prepare_product_packed([-3,5])),-15)
            with self.assertRaises(TypeError):copy.copy(ws)
            with self.assertRaises(TypeError):ws.product([1,2])
            for raw in (b'\x00'*5,b'\x01\0\0\0\x01',
                        b'\x02\0\0\0\0\0',b'\xff'*5):
                with self.assertRaises(ValueError):
                    ws.product(PackedIntegerProduct(raw,1))
            ps=[self.engine.prepare_product_packed(v) for v in cases[:8]]
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(ws.product,ps)),[prod(v) for v in cases[:8]])
        ws.close()
        with self.assertRaises(ValueError):ws.product(ps[0])
        with self.engine.product_packed_workspace(max_bits=8,max_factors=2) as ws:
            with self.assertRaises(ValueError):ws.product(self.engine.prepare_product_packed([1,2,3]))
            with self.assertRaises(ValueError):ws.product(ps[0],max_bits=9)
            with self.assertRaises(ValueError):ws.product(self.engine.prepare_product_packed([0,256]))
            self.assertEqual(ws.product(self.engine.prepare_product_packed([3,5])),15)
        with NativeEngine(self.lib,max_input_bytes=11).product_packed_workspace() as ws:
            with self.assertRaises(NativeInputLimit):
                ws.product(self.engine.prepare_product_packed([2,3]))
        with NativeEngine(self.lib,max_output_bytes=1).product_packed_workspace() as ws:
            with self.assertRaises(NativeOutputLimit):
                ws.product(self.engine.prepare_product_packed([2,3]))
            self.assertEqual(ws.product(self.engine.prepare_product_packed([0,3])),0)

    def test_wide_workspace_native_atomic_and_tls(self):
        raw=self.engine.prepare_product_packed([3,3]).payload
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            with self.engine.product_packed_workspace(max_bits=8,max_factors=2) as ws:
                for p,n,bits,ib,ob,status in (
                    (raw,1,8,64,64,1),(raw[:-1],2,8,64,64,1),
                    (raw,2,9,64,64,1),(raw,2,3,64,64,1),
                    (raw,2,8,11,64,5),(raw,2,8,64,1,4)):
                    out=C.create_string_buffer(b'\x11'*8,8)
                    written=C.c_size_t(999)
                    self.assertEqual(ws._execute(ws._handle,p,len(p),n,bits,ib,ob,
                                                 out,8,C.byref(written)),status)
                    self.assertEqual(written.value,0)
                    self.assertEqual(out.raw,b'\x11'*8)
                    self.assertEqual([f(17) for f in exchange],[17,17])
                self.assertEqual(ws.product(self.engine.prepare_product_packed([3,3])),9)
                self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_workspace_iterator_can_close_without_native_use_after_free(self):
        with self.engine.product_i64_workspace() as ws:
            def closing():
                yield 2
                ws.close()
                yield 3
            with self.assertRaisesRegex(ValueError,'closed'):
                ws.product(closing())
        # A reentrant product during preparation uses no partially prepared
        # native scratch. The outer product is independent.
        with self.engine.product_i64_workspace() as ws:
            def nested():
                yield 2
                self.assertEqual(ws.product([7,9]),63)
                yield 3
            self.assertEqual(ws.product(nested()),6)

    def test_grouped_wide_product_exactness_and_limits(self):
        from math import prod
        from concurrent.futures import ThreadPoolExecutor
        from axiom_gtc import PackedIntegerProduct
        rng=Random(741094)
        x=(1<<127)+7
        y=(1<<255)+13
        cases=[[],[0],[1],[-1],[-1]*100000,[3]*100000,
               [x,-x]*512,[x,y]*128,[x<<i for i in range(0,256,8)],
               [x]*513+[y+i*2 for i in range(128)], [0,x,x],
               [3,6,12,24,-3,-24],[(1<<4095)+1]*32]
        for _ in range(30):
            vals=[]
            for _ in range(12):
                v=rng.getrandbits(rng.choice((2,32,63,128,256,1024)))|1
                vals.extend(v*(-1 if j%2 else 1)<<(8*(j%4))
                            for j in range(rng.randrange(1,20)))
            rng.shuffle(vals)
            cases.append(vals)
        with self.engine.product_packed_workspace(max_bits=2**24) as ws:
            for vals in cases:
                z=prod(vals)
                bits=max([1,z.bit_length(),*(v.bit_length() for v in vals)])
                p=self.engine.prepare_product_packed(vals)
                self.assertEqual(ws.product(p,max_bits=bits,group_repeated=True),z)
                self.assertEqual(ws.product(p,max_bits=bits),z)
                if bits>1:
                    with self.assertRaises(ValueError):
                        ws.product(p,max_bits=bits-1,group_repeated=True)
                self.assertEqual(ws.product(self.engine.prepare_product_packed([3,-5,3]),
                                            group_repeated=True),-45)
            ps=[self.engine.prepare_product_packed(v) for v in cases[:8]]
            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(lambda p:ws.product(p,group_repeated=True),ps)),
                                 [prod(v) for v in cases[:8]])
            with self.assertRaises(TypeError):ws.product(ps[0],group_repeated=1)
            for raw in (b'\x00'*5,b'\x01\0\0\0\x01',b'\x02\0\0\0\0\0'):
                with self.assertRaises(ValueError):
                    ws.product(PackedIntegerProduct(raw,1),group_repeated=True)
            ws._execute_grouped=None
            self.assertEqual(ws.product(ps[0]),1)
            with self.assertRaises(NotImplementedError):ws.product(ps[0],group_repeated=True)
        with NativeEngine(self.lib,max_input_bytes=11).product_packed_workspace() as ws:
            with self.assertRaises(NativeInputLimit):
                ws.product(self.engine.prepare_product_packed([3,3]),group_repeated=True)
        with NativeEngine(self.lib,max_output_bytes=1).product_packed_workspace() as ws:
            with self.assertRaises(NativeOutputLimit):
                ws.product(self.engine.prepare_product_packed([3,3]),group_repeated=True)
            self.assertEqual(ws.product(self.engine.prepare_product_packed([3,0]),
                                        group_repeated=True),0)

    def test_grouped_wide_native_atomic_and_tls(self):
        raw=self.engine.prepare_product_packed([3,3]).payload
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            with self.engine.product_packed_workspace(max_bits=8,max_factors=2) as ws:
                for p,n,bits,ib,ob,status in (
                    (raw,1,8,64,64,1),(raw[:-1],2,8,64,64,1),
                    (raw,2,9,64,64,1),(raw,2,3,64,64,1),
                    (raw,2,8,11,64,5),(raw,2,8,64,1,4)):
                    out=C.create_string_buffer(b'\x11'*8,8)
                    written=C.c_size_t(999)
                    self.assertEqual(ws._execute_grouped(ws._handle,p,len(p),n,bits,ib,ob,
                                                         out,8,C.byref(written)),status)
                    self.assertEqual(written.value,0)
                    self.assertEqual(out.raw,b'\x11'*8)
                    self.assertEqual([f(17) for f in exchange],[17,17])
                self.assertEqual(ws.product(self.engine.prepare_product_packed([3,3]),
                                            group_repeated=True),9)
                self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_adaptive_wide_product_selection_and_limits(self):
        from math import prod
        from axiom_gtc import PackedIntegerProduct
        rng=Random(52093)
        a=(1<<127)+17
        b=(1<<127)+19
        # Same low/high bytes but different middle bits: sampled
        # fingerprints can collide; exact grouping must never merge them.
        collisions=[(1<<255)+(i<<96)+3 for i in range(256)]
        cases=[[],[0],[1],[-1],[3]*100000,[a]*1024,[a,b]*128,
               [a<<i for i in range(0,512,8)],collisions,
               [rng.getrandbits(256)|1 for _ in range(128)],
               [a]*512+[rng.getrandbits(128)|1 for _ in range(512)],
               [0]+[a]*128, [1<<i for i in range(128)]]
        for n in (63,64,65,255,256,257):
            cases.append([rng.getrandbits(32)|1 for _ in range(n)])
            cases.append([a,b]*(n//2)+([a] if n%2 else []))
        with self.engine.product_packed_workspace(max_bits=2**24) as ws:
            for vals in cases:
                z=prod(vals)
                bits=max([1,z.bit_length(),*(v.bit_length() for v in vals)])
                p=self.engine.prepare_product_packed(vals)
                self.assertEqual(ws.product(p,max_bits=bits,adaptive=True),z)
                self.assertEqual(ws.product(p,max_bits=bits),z)
                if bits>1:
                    with self.assertRaises(ValueError):
                        ws.product(p,max_bits=bits-1,adaptive=True)
            p=self.engine.prepare_product_packed([3,5])
            with self.assertRaises(TypeError):ws.product(p,adaptive=1)
            with self.assertRaises(ValueError):
                ws.product(p,adaptive=True,group_repeated=True)
            for raw in (b'\x00'*5,b'\x01\0\0\0\x01',b'\x02\0\0\0\0\0'):
                with self.assertRaises(ValueError):
                    ws.product(PackedIntegerProduct(raw,1),adaptive=True)
            ws._execute_adaptive=None
            self.assertEqual(ws.product(p),15)
            with self.assertRaises(NotImplementedError):ws.product(p,adaptive=True)
        with NativeEngine(self.lib,max_input_bytes=11).product_packed_workspace() as ws:
            with self.assertRaises(NativeInputLimit):
                ws.product(p,adaptive=True)
        with NativeEngine(self.lib,max_output_bytes=1).product_packed_workspace() as ws:
            with self.assertRaises(NativeOutputLimit):
                ws.product(p,adaptive=True)

    def test_adaptive_wide_native_atomic_and_tls(self):
        raw=self.engine.prepare_product_packed([3,3]).payload
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            with self.engine.product_packed_workspace(max_bits=8,max_factors=2) as ws:
                for p,n,bits,ib,ob,status in (
                    (raw,1,8,64,64,1),(raw[:-1],2,8,64,64,1),
                    (raw,2,9,64,64,1),(raw,2,3,64,64,1),
                    (raw,2,8,11,64,5),(raw,2,8,64,1,4)):
                    out=C.create_string_buffer(b'\x11'*8,8)
                    written=C.c_size_t(999)
                    self.assertEqual(ws._execute_adaptive(ws._handle,p,len(p),n,bits,ib,ob,
                                                          out,8,C.byref(written)),status)
                    self.assertEqual(written.value,0)
                    self.assertEqual(out.raw,b'\x11'*8)
                    self.assertEqual([f(17) for f in exchange],[17,17])
                self.assertEqual(ws.product(self.engine.prepare_product_packed([3,3]),
                                            adaptive=True),9)
                self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_compressed_power_product_exactness_and_limits(self):
        from math import prod
        from axiom_gtc import PackedPowerProduct
        import struct
        rng=Random(92187)
        cases=[[],[(0,1)],[(1,100000)],[(-1,99999)],[(3,100000)],
               [(2,100000)],[(0,1),(2**1024,2)],[(2**4095+1,256)],
               [(3,2),(-3,3),(12,4)],[(0,1),(3,99999)]]
        for _ in range(40):
            cases.append([(rng.randrange(-(1<<128),1<<128),rng.randrange(1,20))
                          for _ in range(rng.randrange(0,20))])
        with self.engine.product_packed_workspace(max_bits=2**24) as ws:
            for pairs in cases:
                z=prod(pow(v,e) for v,e in pairs)
                bits=max([1,z.bit_length(),*(v.bit_length() for v,e in pairs)])
                p=self.engine.prepare_product_powers(iter(pairs))
                self.assertIsInstance(p,PackedPowerProduct)
                self.assertEqual(p.count,len(pairs))
                self.assertEqual(ws.product_powers(p,max_bits=bits),z)
                if bits>1:
                    with self.assertRaises(ValueError):
                        ws.product_powers(p,max_bits=bits-1)
                self.assertEqual(ws.product_powers(self.engine.prepare_product_powers([(3,3),(-5,1)])),-135)
                self.assertEqual(ws.product(self.engine.prepare_product_packed([3,5]),adaptive=True),15)
            self.assertEqual(len(self.engine.prepare_product_powers([(1,100000)]).payload),10)
            for raw in (struct.pack('<II',1,0)+b'\0',
                        struct.pack('<II',1,100001)+b'\0',
                        struct.pack('<II',1,1)+b'\1',
                        struct.pack('<II',2,1)+b'\0\0',
                        struct.pack('<II',1,1)+b'\0\0'):
                with self.assertRaises(ValueError):
                    ws.product_powers(PackedPowerProduct(raw,1))
            ws._execute_powers=None
            with self.assertRaises(NotImplementedError):
                ws.product_powers(self.engine.prepare_product_powers([(2,1)]))
        with self.assertRaises(ValueError):ws.product_powers(self.engine.prepare_product_powers([]))
        for pairs in ([(True,1)],[(2,True)],[(2,1.5)]):
            with self.assertRaises(TypeError):self.engine.prepare_product_powers(pairs)
        for pairs in ([(2,0)],[(2,-1)],[(2,100001)],[(0,1),(1,100000)]):
            with self.assertRaises(ValueError):self.engine.prepare_product_powers(pairs)
        with self.engine.product_packed_workspace(max_factors=2,max_bits=8) as ws:
            with self.assertRaises(ValueError):
                ws.product_powers(self.engine.prepare_product_powers([(0,1),(1,2)]))
            with self.assertRaises(ValueError):
                ws.product_powers(self.engine.prepare_product_powers([(0,1),(256,1)]))
            self.assertEqual(ws.product_powers(self.engine.prepare_product_powers([(3,2)])),9)
        p=self.engine.prepare_product_powers([(3,2)])
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=9).prepare_product_powers([(3,2)])
        with NativeEngine(self.lib,max_input_bytes=9).product_packed_workspace() as ws:
            with self.assertRaises(NativeInputLimit):ws.product_powers(p)
        with NativeEngine(self.lib,max_output_bytes=1).product_packed_workspace() as ws:
            with self.assertRaises(NativeOutputLimit):ws.product_powers(p)
            self.assertEqual(ws.product_powers(self.engine.prepare_product_powers([(0,2)])),0)

    def test_power_product_native_atomic_tls(self):
        p=self.engine.prepare_product_powers([(3,2)])
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            with self.engine.product_packed_workspace(max_bits=8,max_factors=2) as ws:
                for raw,n,bits,ib,ob,status in (
                    (p.payload,2,8,64,64,1),(p.payload[:-1],1,8,64,64,1),
                    (p.payload,1,9,64,64,1),(p.payload,1,3,64,64,1),
                    (p.payload,1,8,9,64,5),(p.payload,1,8,64,1,4)):
                    out=C.create_string_buffer(b'\x11'*8,8)
                    written=C.c_size_t(999)
                    self.assertEqual(ws._execute_powers(ws._handle,raw,len(raw),n,bits,ib,ob,
                                                        out,8,C.byref(written)),status)
                    self.assertEqual(written.value,0)
                    self.assertEqual(out.raw,b'\x11'*8)
                    self.assertEqual([f(17) for f in exchange],[17,17])
                self.assertEqual(ws.product_powers(p),9)
                self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_sparse_scalar_exactness_and_boundaries(self):
        rng=Random(57381)
        for width in (63,64,65,511,512,513,4095,4096,4097,16383,16384,
                      16385,65535,65536,65537,262144):
            for k in (1,2,4,5,8,9,16,17):
                x=(1<<(width-1))|sum(1<<p for p in rng.sample(range(width-1),k-1))
                y=(1<<(width-1))|rng.getrandbits(width-1)
                for a,b in ((x,y),(-y,x),(x,-x),(x,y>>3),(0,x)):
                    z=a*b
                    bits=max(1,a.bit_length(),b.bit_length(),z.bit_length())
                    self.assertEqual(self.engine.multiply_integer(a,b,max_bits=bits,sparse=True),z)
                    if bits>1:
                        with self.assertRaises(ValueError):
                            self.engine.multiply_integer(a,b,max_bits=bits-1,sparse=True)
        a=(1<<1048575)|1
        b=(1<<1048575)|rng.getrandbits(1048575)
        self.assertEqual(self.engine.multiply_integer(a,b,sparse=True),a*b)
        with self.assertRaises(TypeError):self.engine.multiply_integer(3,5,sparse=1)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=3).multiply_integer(3,5,sparse=True)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).multiply_integer(3,5,sparse=True)
        self.engine._mul_integer_sparse=None
        self.assertEqual(self.engine.multiply_integer(3,5),15)
        with self.assertRaises(NotImplementedError):
            self.engine.multiply_integer(3,5,sparse=True)

    def test_sparse_scalar_native_atomic_tls(self):
        fn=self.engine._mul_integer_sparse
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            a=b'\0\x03';b=b'\0\x03'
            for x,y,bits,ib,ob,status in ((a,b,3,4,2,1),(a,b,4,3,2,5),
                  (a,b,4,4,1,4),(b'\1',b,4,4,2,1),(b'\0\0',b,4,4,2,1)):
                out=C.create_string_buffer(b'\x11'*8,8)
                written=C.c_size_t(999)
                self.assertEqual(fn(x,len(x),y,len(y),bits,ib,ob,out,8,C.byref(written)),status)
                self.assertEqual(written.value,0)
                self.assertEqual(out.raw,b'\x11'*8)
                self.assertEqual([f(17) for f in exchange],[17,17])
            self.assertEqual(self.engine.multiply_integer(3,3,sparse=True),9)
            self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_signed_sparse_scalar_exactness_and_boundaries(self):
        rng=Random(812365)
        for width in (63,4095,4096,4097,16383,16384,16385,65535,65536,65537,262144):
            y=(1<<(width-1))|rng.getrandbits(width-1)
            for k in (1,2,4,8,9):
                run=width//(2*k)
                x=sum(((1<<run)-1)<<(width-run-i*(width//k)) for i in range(k))
                for a,b in ((x,y),(-y,x),(x,-x),(x,y>>3),(0,x)):
                    z=a*b
                    bits=max(1,a.bit_length(),b.bit_length(),z.bit_length())
                    self.assertEqual(self.engine.multiply_integer(a,b,max_bits=bits,signed_sparse=True),z)
                    if bits>1:
                        with self.assertRaises(ValueError):
                            self.engine.multiply_integer(a,b,max_bits=bits-1,signed_sparse=True)
            x=(1<<width)-1
            self.assertEqual(self.engine.multiply_integer(x,y,signed_sparse=True),x*y)
            self.assertEqual(self.engine.multiply_integer(x,1<<(width-1),signed_sparse=True),
                             x<<(width-1))
        x=(1<<1048576)-1
        y=(1<<1048575)|rng.getrandbits(1048575)
        self.assertEqual(self.engine.multiply_integer(x,y,signed_sparse=True),x*y)
        with self.assertRaises(TypeError):self.engine.multiply_integer(3,5,signed_sparse=1)
        with self.assertRaises(ValueError):
            self.engine.multiply_integer(3,5,sparse=True,signed_sparse=True)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=3).multiply_integer(3,5,signed_sparse=True)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).multiply_integer(3,5,signed_sparse=True)
        self.engine._mul_integer_signed_sparse=None
        self.assertEqual(self.engine.multiply_integer(3,5),15)
        with self.assertRaises(NotImplementedError):
            self.engine.multiply_integer(3,5,signed_sparse=True)

    def test_signed_sparse_scalar_native_atomic_tls(self):
        fn=self.engine._mul_integer_signed_sparse
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            a=b'\0\x03';b=b'\0\x03'
            for x,y,bits,ib,ob,status in ((a,b,3,4,2,1),(a,b,4,3,2,5),
                  (a,b,4,4,1,4),(b'\1',b,4,4,2,1),(b'\0\0',b,4,4,2,1)):
                out=C.create_string_buffer(b'\x11'*8,8)
                written=C.c_size_t(999)
                self.assertEqual(fn(x,len(x),y,len(y),bits,ib,ob,out,8,C.byref(written)),status)
                self.assertEqual(written.value,0)
                self.assertEqual(out.raw,b'\x11'*8)
                self.assertEqual([f(17) for f in exchange],[17,17])
            self.assertEqual(self.engine.multiply_integer(3,3,signed_sparse=True),9)
            self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):
                f(previous)

    def test_sparse_convolution_products(self):
        rng=Random(71832)
        for width in (4096,16384,16385,65536,262144,1048576):
            for k in (2,4,8,16):
                a=(1<<(width-1))|sum(1<<p for p in rng.sample(range(width-1),k-1))
                b=(1<<(width-1))|sum(1<<p for p in rng.sample(range(width-1),k-1))
                for x,y in ((a,b),(a,-a),(-b,a),(a,(1<<width)-1)):
                    z=x*y
                    bits=z.bit_length()
                    self.assertEqual(self.engine.multiply_integer(x,y,max_bits=bits,convolution=True),z)
                    with self.assertRaises(ValueError):
                        self.engine.multiply_integer(x,y,max_bits=bits-1,convolution=True)
        with self.assertRaises(ValueError):
            self.engine.multiply_integer(3,5,signed_sparse=True,convolution=True)
        with self.assertRaises(TypeError):
            self.engine.multiply_integer(3,5,convolution=1)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=3).multiply_integer(3,5,convolution=True)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).multiply_integer(3,5,convolution=True)
        self.engine._mul_integer_convolution=None
        self.assertEqual(self.engine.multiply_integer(3,5),15)
        with self.assertRaises(NotImplementedError):
            self.engine.multiply_integer(3,5,convolution=True)

    def test_convolution_naf_carry_across_binary_gaps(self):
        rng=Random(920184)
        for width in (4096,16384,65536,262144,1048576):
            for holes in (1,2,6,7,8,12,15,16,17):
                x=((1<<width)-1)^sum(1<<p for p in rng.sample(range(1,width-2),holes))
                y=((1<<width)-1)^sum(1<<p for p in rng.sample(range(1,width-2),holes))
                dense=(1<<(width-1))|rng.getrandbits(width-1)
                alternating=((1<<width)-1)^sum(1<<(2*j+1) for j in range(holes))
                for a,b in ((x,y),(-y,x),(x,-x),(x,dense),(dense,-x),(alternating,y)):
                    expected=a*b
                    bits=expected.bit_length()
                    self.assertEqual(self.engine.multiply_integer(a,b,max_bits=bits,convolution=True),expected)
                    with self.assertRaises(ValueError):
                        self.engine.multiply_integer(a,b,max_bits=bits-1,convolution=True)
        # Exhaustive short patterns lifted above the sparse-dispatch width.
        y=(1<<16383)|(1<<4096)|3
        for i in range(1024):
            x=(1<<16383)|i
            if not i&1:x=-x
            self.assertEqual(self.engine.multiply_integer(x,y,convolution=True),x*y)

    def test_packed_signed_products_and_exact_limits(self):
        rng=Random(70291)
        for width in (64,4096,65536,262144,1048576):
            for k in (1,2,4,8,16):
                def terms():
                    pos=sorted(rng.sample(range(0,width-2*k+1),k-1))
                    return [(v+2*i,rng.choice((-1,1))) for i,v in enumerate(pos)]+[(width-1,1)]
                x,y=terms(),terms()
                a=-sum(d*(1<<i) for i,d in x)
                b=sum(d*(1<<i) for i,d in y)
                p=self.engine.prepare_signed_terms(iter(x),negative=True)
                q=self.engine.prepare_signed_terms(y)
                z=a*b
                bits=z.bit_length()
                self.assertEqual(len(p),1+5*k)
                self.assertEqual(self.engine.multiply_signed_packed(p,q,max_bits=bits),z)
                self.assertEqual(self.engine.multiply_signed_packed(q,p,max_bits=bits),z)
                with self.assertRaises(ValueError):
                    self.engine.multiply_signed_packed(p,q,max_bits=bits-1)
        p=self.engine.prepare_signed_terms([(0,-1),(64,1)],negative=True)
        q=self.engine.prepare_signed_terms([(0,1)])
        self.assertEqual(self.engine.multiply_signed_packed(p,q,max_bits=64),-((1<<64)-1))
        self.assertEqual(self.engine.multiply_signed_packed(b'\0',q,max_bits=1),0)
        for terms in ([(0,-1)],[(0,1),(1,1)],[(4,1),(2,1)],[(0,0)],
                      [(2*i,1) for i in range(17)]):
            with self.assertRaises(ValueError):self.engine.prepare_signed_terms(terms)
        for terms in ([(True,1)],[(0,True)]):
            with self.assertRaises(TypeError):self.engine.prepare_signed_terms(terms)
        with self.assertRaises(ValueError):self.engine.prepare_signed_terms([],negative=True)
        with self.assertRaises(TypeError):self.engine.prepare_signed_terms([],negative=1)
        for bad in (b'',b'\1',b'\2',b'\0\0',b'\0\0\0\0\0\1',
                    b'\0\0\0\0\0\2',b'\0'+b'\0'*85):
            with self.assertRaises(ValueError):
                self.engine.multiply_signed_packed(bad,b'\0')
        with self.assertRaises(TypeError):self.engine.multiply_signed_packed(bytearray(q),q)
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=5).prepare_signed_terms([(0,1)])
        with self.assertRaises(NativeInputLimit):
            NativeEngine(self.lib,max_input_bytes=11).multiply_signed_packed(q,q)
        with self.assertRaises(NativeOutputLimit):
            NativeEngine(self.lib,max_output_bytes=1).multiply_signed_packed(q,q)
        self.engine._mul_signed_packed=None
        with self.assertRaises(NotImplementedError):self.engine.multiply_signed_packed(q,q)
        self.assertEqual(self.engine.multiply_integer(3,5),15)

    def test_packed_signed_native_atomic_tls(self):
        fn=self.engine._mul_signed_packed
        p=self.engine.prepare_signed_terms([(0,-1),(4,1)])
        q=self.engine.prepare_signed_terms([(0,1)])
        exchange=[self.engine._lib.gtc_exchange_input_limit,self.engine._lib.gtc_exchange_output_limit]
        old=[f(17) for f in exchange]
        try:
            for a,b,bits,ib,ob,status in ((p,q,3,64,64,1),(p,q,4,16,64,5),
                  (p,q,4,64,1,4),(b'\1',q,4,64,64,1),(b'\0',b'\1',4,64,64,1)):
                out=C.create_string_buffer(b'\x11'*8,8)
                written=C.c_size_t(999)
                self.assertEqual(fn(a,len(a),b,len(b),bits,ib,ob,out,8,C.byref(written)),status)
                self.assertEqual(written.value,0)
                self.assertEqual(out.raw,b'\x11'*8)
                self.assertEqual([f(17) for f in exchange],[17,17])
            self.assertEqual(self.engine.multiply_signed_packed(p,q,max_bits=4),15)
            self.assertEqual([f(17) for f in exchange],[17,17])
        finally:
            for f,previous in zip(exchange,old):f(previous)
