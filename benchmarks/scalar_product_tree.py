"""Native product-tree A/B: normal and -DGTC_PRODUCT_SEQUENTIAL builds.

Same compiler/flags except the diagnostic macro. Raw ABI, not public wrapper.
Usage: python benchmarks/scalar_product_tree.py normal.so sequential.so
"""
import ctypes as C
import math
import random
import statistics
import time
import csv
import sys
from pathlib import Path

S=C.c_size_t
P=C.c_char_p
CAP=64*1024**2

def main():
    if len(sys.argv)!=3:
        raise SystemExit(__doc__)
    libs=[C.CDLL(str(Path(x).resolve())) for x in sys.argv[1:]]
    for lib in libs:
        f=lib.gtc_product_integers_limited
        f.argtypes=[C.POINTER(P),C.POINTER(S),S,S,S,S,C.c_void_p,S,C.POINTER(S)]
        f.restype=C.c_int
    f=libs[0].gtc_mul_integer_limited
    f.argtypes=[P,S,P,S,S,S,S,C.c_void_p,S,C.POINTER(S)]
    f.restype=C.c_int
    def pack(x):
        return bytes([x<0])+abs(x).to_bytes((x.bit_length()+7)//8,'little')
    def args(v):
        return (P*len(v))(*v),(S*len(v))(*map(len,v)),len(v)
    rng=random.Random(38491)
    # Advance the same deterministic random stream as the local test pilot.
    for _ in range(600):
        for width in [rng.choice([0,1,7,8,31,64,65,127,256,1024]) for _ in range(rng.randrange(0,40))]:
            rng.randrange(-(1<<width),1<<width)
    w=csv.writer(sys.stdout)
    w.writerow(['factors','bits','python_math_prod_us','native_fold_us',
        'native_tree_pack_inclusive_us','native_tree_prepacked_us',
        'native_sequential_prepacked_us','tree_vs_fold','tree_vs_sequential'])
    for n,b in [(16,32),(128,32),(1024,32),(8192,32),(16,256),(128,256),
                (1024,256),(16,1024),(128,1024),(1024,1024),(64,4096),(256,4096)]:
        vals=[(1<<(b-1))|rng.getrandbits(b-1) for _ in range(n)]
        vals[0]=-vals[0]
        expected=math.prod(vals)
        v=list(map(pack,vals));a=args(v);bits=n*b;cap=1+(bits+7)//8
        out=C.create_string_buffer(cap);written=S()
        def unpack():
            r=out.raw[:written.value]
            return (-1 if r[0] else 1)*int.from_bytes(r[1:],'little')
        def native(lib,aa):
            if lib.gtc_product_integers_limited(*aa,bits,CAP,CAP,out,cap,C.byref(written)):
                raise RuntimeError('native tree rejected')
            return unpack()
        def fold():
            z=1
            for x in v:
                p=pack(z)
                if f(p,len(p),x,len(x),bits,CAP,CAP,out,cap,C.byref(written)):
                    raise RuntimeError('native fold rejected')
                z=unpack()
            return z
        routes=[lambda:math.prod(vals),fold,
                lambda:native(libs[0],args(list(map(pack,vals)))),
                lambda:native(libs[0],a),lambda:native(libs[1],a)]
        for fn in routes:
            if fn()!=expected:raise AssertionError('initial result mismatch')
        samples=[[] for _ in routes];reps=[]
        for fn in routes:
            t=time.perf_counter();fn();dt=time.perf_counter()-t
            reps.append(max(1,min(1000,int(.007/max(dt,1e-8)))))
        for _ in range(5):
            order=list(range(5));rng.shuffle(order)
            for i in order:
                t=time.perf_counter_ns()
                for _ in range(reps[i]):z=routes[i]()
                samples[i].append((time.perf_counter_ns()-t)/reps[i]/1000)
                if z!=expected:raise AssertionError('timed result mismatch')
        s=list(map(statistics.median,samples))
        w.writerow([n,b,*[round(x,3) for x in s],round(s[1]/s[2],3),round(s[4]/s[3],3)])
        sys.stdout.flush()

if __name__=='__main__':main()
