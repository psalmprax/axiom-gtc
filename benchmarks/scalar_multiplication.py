"""Rotated scalar multiplication pilot using explicit native ABI symbols.

Pass the previous and candidate native libraries compiled with the same flags.
Prepared input and setup-inclusive routes return Python integers. The ABI
probe bypasses NativeEngine's additional policy/lifecycle overhead; this is
not a full public API benchmark. FLINT is included if installed.
"""
import argparse
import csv
import ctypes as C
from pathlib import Path
import random
import statistics
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',required=True)
    parser.add_argument('--candidate',required=True)
    parser.add_argument('--trials',type=int,default=7)
    args=parser.parse_args()
    if args.trials<3:raise ValueError('at least three trials')
    S=C.c_size_t;V=C.c_void_p
    libs=[C.CDLL(str(Path(x).resolve())) for x in (args.baseline,args.candidate)]
    dots=[lib.gtc_dot_binary for lib in libs]
    for f in dots:
        f.argtypes=[C.c_char_p,S,S,C.c_char_p,S,S,S,C.c_uint64,V,S,C.POINTER(S)]
        f.restype=C.c_int
    scalar=libs[1].gtc_mul_integer
    scalar.argtypes=[C.c_char_p,S,C.c_char_p,S,S,V,S,C.POINTER(S)]
    scalar.restype=C.c_int
    prep=libs[1].gtc_integer_prepare
    prep.argtypes=[C.c_char_p,S,S,C.POINTER(V)];prep.restype=C.c_int
    free=libs[1].gtc_integer_free
    free.argtypes=[V];free.restype=None
    product=libs[1].gtc_mul_prepared_integer
    product.argtypes=[V,V,S,V,S,C.POINTER(S)];product.restype=C.c_int
    try:
        from flint import fmpz
    except ImportError:
        fmpz=None
    rng=random.Random(3107)
    writer=csv.writer(sys.stdout)
    writer.writerow(['bits','route','median_ns','trials','iterations'])
    for w in (64,128,256,512,1024,1900,2048,2049,4096,16384,65536,262144,1048576):
        a=(1<<(w-1))|rng.getrandbits(w-1)
        b=-((1<<(w-1))|rng.getrandbits(w-1))
        expected=a*b;size=(w+7)//8;cap=1+(2*w+7)//8
        def pack(x):
            return bytes([x<0])+abs(x).to_bytes((x.bit_length()+7)//8,'little')
        def dotpack(x):
            z=abs(x).to_bytes(size,'little')
            return z+z+bytes([x<0])
        A,B=pack(a),pack(b);D,E=dotpack(a),dotpack(b)
        out=C.create_string_buffer(cap);written=S()
        def unpack():
            raw=out.raw[:written.value]
            return (-1 if raw[0] else 1)*int.from_bytes(raw[1:],'little')
        def scal(x,y):
            if scalar(x,len(x),y,len(y),2*w,out,cap,C.byref(written)):
                raise RuntimeError('scalar rejected')
            return unpack()
        def dot(f):
            if f(D,len(D),size,E,len(E),size,1,1,out,cap,C.byref(written)):
                raise RuntimeError('dot rejected')
            return unpack()
        def prepare(x):
            h=V()
            if prep(x,len(x),2*w,C.byref(h)):
                raise RuntimeError('preparation rejected')
            return h
        def retained(x,y):
            if product(x,y,2*w,out,cap,C.byref(written)):
                raise RuntimeError('prepared multiplication rejected')
            return unpack()
        def retained_one_shot():
            x=prepare(A)
            try:
                y=prepare(B)
                try:return retained(x,y)
                finally:free(y)
            finally:free(x)
        ha=prepare(A)
        hb=V()
        try:
            hb=prepare(B)
            routes={
                'prepared_reuse':lambda:retained(ha,hb),
                'prepared_setup_inclusive':retained_one_shot,
                'python_int':lambda:a*b,
                'scalar_prepacked':lambda:scal(A,B),
                'scalar_pack_inclusive':lambda:scal(pack(a),pack(b)),
            }
            if w<=2048:
                routes.update(old_dot_prepacked=lambda:dot(dots[0]),
                              new_dot_prepacked=lambda:dot(dots[1]))
            if fmpz is not None:
                fa,fb=fmpz(a),fmpz(b)
                routes.update(flint_prepared=lambda:int(fa*fb),
                              flint_conversion_inclusive=lambda:int(fmpz(a)*fmpz(b)))
            reps={};samples={k:[] for k in routes}
            for k,fn in routes.items():
                if fn()!=expected:raise AssertionError((w,k,'wrong initial result'))
                n=1
                while True:
                    t=time.perf_counter_ns()
                    for _ in range(n):z=fn()
                    if time.perf_counter_ns()-t>=3_000_000 or n>=65536:break
                    n*=2
                reps[k]=n
            for _ in range(args.trials):
                order=list(routes);rng.shuffle(order)
                for k in order:
                    fn=routes[k];n=reps[k];t=time.perf_counter_ns()
                    for i in range(n):z=fn()
                    elapsed=time.perf_counter_ns()-t
                    if z!=expected:raise AssertionError((w,k,'wrong timed result'))
                    samples[k].append(elapsed/n)
            for key,ss in samples.items():
                writer.writerow([w,key,round(statistics.median(ss),2),len(ss),reps[key]])
        finally:
            free(ha)
            if hb.value:free(hb)


if __name__=='__main__':main()
