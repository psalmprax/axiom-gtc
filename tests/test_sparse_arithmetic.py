import os,unittest,random,math,struct,copy
from axiom_gtc import NativeEngine,NativeInputLimit,NativeOutputLimit,signed_to_int

@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'),'native library not configured')
class SparseArithmeticTests(unittest.TestCase):
    def setUp(self):
        self.lib=os.environ['GTC_NATIVE_LIBRARY'];self.engine=NativeEngine(self.lib)

    def test_compressed_integer_and_chain(self):
        r=random.Random(58231)
        with self.engine.sparse_arithmetic_workspace() as ws:
            for width in (64,4096,1048576):
                for k in (1,2,4,8,16):
                    def operand():
                        positions=sorted(r.sample(range(width-k),k-1))
                        return ws.prepare_signed([(p+i,r.choice((-1,1))) for i,p in enumerate(positions)]+[(width-1,1)])
                    a,b=operand(),operand();z=signed_to_int(a)*signed_to_int(b)
                    for workers in (1,4):
                        p=ws.multiply_signed(a,b,max_bits=z.bit_length(),workers=workers)
                        self.assertEqual(signed_to_int(p),z)
                    with self.assertRaises(ValueError):ws.multiply_signed(a,b,max_bits=z.bit_length()-1)
            a=ws.prepare_signed([(0,1),(1000000,1)],negative=True)
            result=ws.product_signed([a]*8,max_bits=2**24)
            self.assertEqual(signed_to_int(result),signed_to_int(a)**8)
            self.assertEqual(signed_to_int(ws.product_signed([])),1)
            self.assertEqual(ws.product_signed([a,b'\0']),b'\0')
            with self.assertRaises(ValueError):ws.product_signed([b'\0',b'\1'])
            with self.assertRaises(TypeError):copy.copy(ws)
            for raw in (b'\1',b'\2',b'\0'+struct.pack('<IB',1,1)):
                with self.assertRaises(ValueError):ws.multiply_signed(raw,b'\0')
            a=ws.prepare_signed([(2*i,1) for i in range(256)])
            b=ws.prepare_signed([(1024*i,1) for i in range(256)])
            with self.assertRaises(ValueError):ws.multiply_signed(a,b,workers=4)
        with self.assertRaises(ValueError):ws.multiply_signed(b'\0',b'\0')

    def test_poly_parallel_and_limits(self):
        r=random.Random(8921)
        with self.engine.sparse_arithmetic_workspace() as ws:
            for n in (0,1,16,128,256):
                a=[(i,r.choice((-32768,-1,1,32767))) for i in sorted(r.sample(range(10000),n))]
                b=[(i,r.choice((-32768,-1,1,32767))) for i in sorted(r.sample(range(10000),n))]
                expected={}
                for i,x in a:
                    for j,y in b:expected[i+j]=expected.get(i+j,0)+x*y
                expected=tuple(sorted((i,x) for i,x in expected.items() if x))
                p,q=ws.prepare_polynomial(a),ws.prepare_polynomial(b)
                for workers in (1,2,4):self.assertEqual(ws.multiply_polynomial(p,q,workers=workers),expected)
            with self.assertRaises(ValueError):ws.prepare_polynomial([(1,32768)])
            with self.assertRaises(ValueError):ws.prepare_polynomial([(1,1),(1,2)])
        with NativeEngine(self.lib,max_input_bytes=11).sparse_arithmetic_workspace() as ws:
            a=ws.prepare_signed([(0,1)])
            with self.assertRaises(NativeInputLimit):ws.multiply_signed(a,a)
        with NativeEngine(self.lib,max_output_bytes=1).sparse_arithmetic_workspace() as ws:
            a=ws.prepare_signed([(0,1)])
            with self.assertRaises(NativeOutputLimit):ws.multiply_signed(a,a)
            self.assertEqual(ws.multiply_signed(a,b'\0'),b'\0')

    def test_wide_parallel_workspace(self):
        r=random.Random(1123)
        vals=[(1<<1023)|r.getrandbits(1023) for _ in range(1024)]
        packed=self.engine.prepare_product_packed(vals)
        expected=math.prod(vals)
        with self.engine.product_packed_workspace(max_bits=2**24) as ws:
            for workers in (1,2,3,4):
                self.assertEqual(ws.product(packed,adaptive=True,workers=workers),expected)
            with self.assertRaises(ValueError):ws.product(packed,adaptive=True,workers=5)
            with self.assertRaises(ValueError):ws.product(packed,workers=2)
            with self.assertRaises(ValueError):ws.product(packed,max_bits=expected.bit_length()-1,adaptive=True,workers=4)
            self.assertEqual(ws.product(self.engine.prepare_product_packed([3,5]),adaptive=True,workers=4),15)

    def test_explicit_decode_borrow(self):
        def canonical(n):
            negative=n<0;n=abs(n);i=0;data=bytearray([negative])
            while n:
                low=(n&-n).bit_length()-1;n>>=low;i+=low
                d=2-(n&3);data.extend(struct.pack('<IB',i,d<0));n=(n-d)>>1;i+=1
            return bytes(data)
        for n in range(-4096,4097):
            self.assertEqual(signed_to_int(canonical(n)),n)
        for bit in (7,8,9,63,64,65,1000000,2**24):
            for sign in (-1,1):
                n=sign*((1<<bit)-1)
                self.assertEqual(signed_to_int(canonical(n)),n)
        for bad in (b'\1',b'\2',b'\0'+struct.pack('<IB',0,1)):
            with self.assertRaises(ValueError):signed_to_int(bad)

    def test_hybrid_extended_output_and_dense_fallback(self):
        from axiom_gtc import hybrid_to_int
        with self.engine.sparse_arithmetic_workspace() as ws:
            a=ws.prepare_hybrid_signed([(i*1000,1) for i in range(32)])
            b=ws.prepare_hybrid_signed([(i*32000,1) for i in range(32)],negative=True)
            z=hybrid_to_int(a)*hybrid_to_int(b)
            result=ws.multiply_hybrid(a,b,workers=4,max_bits=z.bit_length())
            self.assertEqual(result[0],0);self.assertEqual(len(result),5122)
            self.assertEqual(hybrid_to_int(result),z)
            with self.assertRaises(ValueError):ws.multiply_hybrid(a,b,max_bits=z.bit_length()-1)
            a=ws.prepare_hybrid_signed([(2*i,1) for i in range(65)])
            b=ws.prepare_hybrid_signed([(130*i,1) for i in range(65)])
            result=ws.multiply_hybrid(a,b)
            self.assertEqual(result[0],1)
            self.assertEqual(hybrid_to_int(result),hybrid_to_int(a)*hybrid_to_int(b))
            factors=[a,b,ws.prepare_hybrid_integer(-9)]
            self.assertEqual(hybrid_to_int(ws.product_hybrid(factors,workers=4)),
                             math.prod(map(hybrid_to_int,factors)))
            self.assertEqual(hybrid_to_int(ws.product_hybrid([])),1)
            self.assertEqual(ws.product_hybrid([a,b'\0\0']),b'\0\0')
            with self.assertRaises(ValueError):ws.product_hybrid([b'\0\0',b'\1\1'])
            with self.assertRaises(ValueError):ws.product_hybrid([a]*1025)
            with self.assertRaises(ValueError):ws.multiply_hybrid(b'\0\0',b'\1\0\0')
            # Persistent lanes survive alternating worker counts and repeated calls.
            a=ws.prepare_hybrid_signed([(i*2048,1) for i in range(256)])
            b=ws.prepare_hybrid_signed([(i*2048+2,1) for i in range(256)])
            expected=hybrid_to_int(a)*hybrid_to_int(b)
            for workers in (4,1,2,4,3,1):
                self.assertEqual(hybrid_to_int(ws.multiply_hybrid(a,b,workers=workers)),expected)
        with self.assertRaises(ValueError):ws.multiply_hybrid(a,b)
        with NativeEngine(self.lib,max_input_bytes=5).sparse_arithmetic_workspace() as ws:
            with self.assertRaises(NativeInputLimit):ws.multiply_hybrid(b'\1\0\1',b'\1\0\1')
        with NativeEngine(self.lib,max_output_bytes=1).sparse_arithmetic_workspace() as ws:
            with self.assertRaises(NativeOutputLimit):ws.multiply_hybrid(b'\0\0',b'\0\0')
            with self.assertRaises(NativeOutputLimit):ws.product_hybrid([])

    def test_hybrid_recompression_and_mixed_horner(self):
        from axiom_gtc import hybrid_to_int
        r=__import__('random').Random(92187)
        with self.engine.sparse_arithmetic_workspace() as ws:
            for width in (64,4096,65536,262144,1048576):
                a=(1<<width)-1
                b=(1<<(width-1))|r.getrandbits(width-1)
                for x,y in ((a,-b),(a,a),(1<<(width-1),1<<(width-1)),
                            (-(1<<(width-1))-1,-1),(b,b)):
                    p,q=map(ws.prepare_hybrid_integer,(x,y))
                    bits=(x*y).bit_length()
                    result=ws.multiply_hybrid(p,q,max_bits=bits,recompress=True)
                    self.assertEqual(hybrid_to_int(result),x*y)
                    self.assertEqual(hybrid_to_int(ws.multiply_hybrid(q,p,max_bits=bits,recompress=True)),x*y)
                    with self.assertRaises(ValueError):
                        ws.multiply_hybrid(p,q,max_bits=bits-1,recompress=True)
                    if width>=64 and x==y==1<<(width-1):self.assertEqual(result[0],0)
            p=ws.prepare_hybrid_integer((1<<65536)+1)
            q=ws.prepare_hybrid_signed([(0,-1),(65536,1)])
            result=ws.product_hybrid([p,q,p,q],recompress=True)
            self.assertEqual(hybrid_to_int(result),((1<<131072)-1)**2)
            with self.assertRaises(TypeError):ws.multiply_hybrid(p,q,recompress=1)
            with self.assertRaises(ValueError):ws.multiply_hybrid(b'\0\0',b'\1\1',recompress=True)
        with NativeEngine(self.lib,max_output_bytes=7).sparse_arithmetic_workspace() as ws:
            p=ws.prepare_hybrid_integer(1<<65536)
            self.assertEqual(len(ws.multiply_hybrid(p,p,recompress=True)),7)
            with self.assertRaises(NativeOutputLimit):ws.multiply_hybrid(p,p)

    def test_owned_hybrid_exact_size_and_release(self):
        from axiom_gtc import hybrid_to_int
        with self.engine.sparse_arithmetic_workspace() as ws:
            a=ws.prepare_hybrid_integer(1<<4000000)
            result=ws.multiply_hybrid(a,a,max_bits=2**24,recompress=True)
            self.assertEqual(len(result),7)
            self.assertEqual(hybrid_to_int(result),1<<8000000)
            self.assertIsNone(ws._out)
            # Dense output also uses the owned path; no retained dense buffer.
            b=ws.prepare_hybrid_integer((1<<100000)-1)
            self.assertEqual(hybrid_to_int(ws.multiply_hybrid(b,b)),((1<<100000)-1)**2)
            self.assertIsNone(ws._out)
            # Explicit old-library fallback remains valid.
            ws._owned=None
            self.assertEqual(hybrid_to_int(ws.multiply_hybrid(b,b)),((1<<100000)-1)**2)
            self.assertIsNotNone(ws._out)
