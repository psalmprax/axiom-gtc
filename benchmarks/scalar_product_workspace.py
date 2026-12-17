"""Matched workspace vs existing packed int64 ABI; oracle and atomicity checks.

Usage: python benchmarks/scalar_product_workspace.py native.so portable.so
Build the candidate both normally and with GTC_PORTABLE_DOT_IMPORT.
"""
import ctypes as C
import random, math, statistics, time, csv, sys, struct
from pathlib import Path
S=C.c_size_t; V=C.c_void_p; P=C.c_char_p
CAP=64*1024**2

def balanced(vals):
    if len(vals)<=16:return math.prod(vals)
    m=len(vals)//2
    return balanced(vals[:m])*balanced(vals[m:])

def configure(path):
    lib=C.CDLL(str(Path(path).resolve()))
    old=lib.gtc_product_i64_le_limited; old.argtypes=[P,S,S,S,S,S,V,S,C.POINTER(S)]; old.restype=C.c_int
    create=lib.gtc_product_i64_workspace_create;create.argtypes=[S,S,C.POINTER(V)];create.restype=C.c_int
    free=lib.gtc_product_i64_workspace_free;free.argtypes=[V];free.restype=None
    run=lib.gtc_product_i64_workspace_execute;run.argtypes=[V,P,S,S,S,S,S,V,S,C.POINTER(S)];run.restype=C.c_int
    return old,create,free,run

def pack(vals):return struct.pack('<'+'q'*len(vals),*vals)
def decode(out,n):
    r=C.string_at(out,n);return (-1 if r[0] else 1)*int.from_bytes(r[1:],'little')
def tests(api):
    old,create,free,run=api;h=V();assert create(100000,2**24,C.byref(h))==0
    rng=random.Random(82671);cases=0
    try:
        for vals in [[],[0],[1],[-1],[-2**63],[2**63-1],[-2**63,-2**63],[0,-2**63],[-1]*100000,[2]*100000,[3]*8192,[2**40]*64]+[[rng.randrange(-(1<<w),(1<<w)) for w in [rng.choice([0,1,2,7,15,32,63]) for _ in range(rng.randrange(0,200))]] for _ in range(500)]:
            z=balanced(vals);bit=max([1,z.bit_length(),*(x.bit_length() for x in vals)]);raw=pack(vals);cap=1+(max(1,z.bit_length())+7)//8
            for bits,ib,ob,outcap,expected in [(bit,CAP,CAP,cap,0),(max(1,bit-1),CAP,CAP,cap,1 if bit>1 else 0),(bit,max(1,len(raw)-1),CAP,cap,5 if len(raw)>1 else 0),(bit,CAP,max(1,cap-1),cap,4 if z else 0),(bit,CAP,CAP,cap-1,4 if z else 0)]:
                if z==0 and outcap==0:expected=4
                out=C.create_string_buffer(b'\x11'*cap,cap);written=S(999)
                status=run(h,raw,len(raw),len(vals),bits,ib,ob,out,outcap,C.byref(written))
                assert status==expected,(len(vals),bit,bits,ib,ob,outcap,status,expected)
                if status:assert written.value==0 and out.raw==b'\x11'*cap
                else:assert decode(out,written.value)==z
                cases+=1
            out=C.create_string_buffer(cap);written=S();assert old(raw,len(raw),len(vals),bit,CAP,CAP,out,cap,C.byref(written))==0 and decode(out,written.value)==z;cases+=1
        for n,bits in [(100001,64),(1,0),(1,2**24+1)]:
            bad=V(123);assert create(n,bits,C.byref(bad))==1 and not bad.value;cases+=1
        small=V();assert create(2,8,C.byref(small))==0
        try:
            raw=pack([3,3,3]);out=C.create_string_buffer(b'\x11'*8,8)
            for size,n,bits,ib,ob in [(24,3,8,24,8),(16,2,9,24,8),(15,2,8,24,8),(16,2,8,0,8),(16,2,8,24,0)]:
                w=S(999);assert run(small,raw,size,n,bits,ib,ob,out,8,C.byref(w))==1 and w.value==0 and out.raw==b'\x11'*8;cases+=1
            w=S();assert run(small,raw,16,2,8,16,8,out,8,C.byref(w))==0 and decode(out,w.value)==9;cases+=1
        finally:free(small)
    finally:free(h)
    return cases

def benchmark(api):
    old,create,free,run=api;rng=random.Random(5931);writer=csv.writer(sys.stdout);writer.writerow(['family','factors','baseline_us','workspace_us','cold_workspace_us','speedup','cold_speedup','iterations'])
    for family,n,bits in [('uniform',128,3),('uniform',1024,3),('uniform',8192,3),('uniform',128,32),('uniform',1024,32),('uniform',8192,32),('uniform',128,63),('uniform',1024,63),('uniform',8192,63),('even',8192,63),('powers2',1024,63),('powers2',8192,63),('powers2',100000,16),('units',8192,1),('mixed',8192,63),('zero',8192,63)]:
        data=[]
        for _ in range(4):
            if family=='uniform':vals=[rng.randrange(1<<(bits-1),1<<bits) for i in range(n)]
            elif family=='even':vals=[(rng.randrange(1,1<<31)<<32) for i in range(n)]
            elif family=='powers2':vals=[1<<rng.randrange(0,bits) for i in range(n)]
            elif family=='units':vals=[1 if rng.random()<.95 else 7 for i in range(n)]
            elif family=='mixed':vals=[rng.randrange(1,1<<rng.choice([3,8,32,63])) for i in range(n)]
            else:vals=[rng.randrange(1,1<<63) for i in range(n)];vals[n//2]=0
            vals[0]=-vals[0];data.append((pack(vals),balanced(vals)))
        maxbits=max(64,n*bits);cap=1+(maxbits+7)//8;out=C.create_string_buffer(cap);w=S();h=V();assert create(n,maxbits,C.byref(h))==0
        def call(i,idx):
            raw,z=data[idx%len(data)]
            if i==0:s=old(raw,len(raw),n,maxbits,CAP,CAP,out,cap,C.byref(w))
            elif i==1:s=run(h,raw,len(raw),n,maxbits,CAP,CAP,out,cap,C.byref(w))
            else:
                fresh=V();assert create(n,maxbits,C.byref(fresh))==0
                try:s=run(fresh,raw,len(raw),n,maxbits,CAP,CAP,out,cap,C.byref(w))
                finally:free(fresh)
            assert s==0;return decode(out,w.value)
        try:
            for i in range(3):
                for j,(_,z) in enumerate(data):assert call(i,j)==z
            t=time.perf_counter_ns();call(0,0);elapsed=time.perf_counter_ns()-t
            reps=max(1,min(3000,int(8_000_000/max(elapsed,1))));samples=[[] for i in range(3)]
            for _ in range(9):
                order=list(range(3));rng.shuffle(order)
                for i in order:
                    t=time.perf_counter_ns()
                    for j in range(reps):z=call(i,j)
                    samples[i].append((time.perf_counter_ns()-t)/reps/1000)
                    assert z==data[(reps-1)%4][1]
            a,b,c=map(statistics.median,samples);writer.writerow([family+'-'+str(bits),n,round(a,3),round(b,3),round(c,3),round(a/b,3),round(a/c,3),reps]);sys.stdout.flush()
        finally:free(h)

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit(__doc__)
    native=configure(sys.argv[1]);portable=configure(sys.argv[2])
    print('native checks',tests(native),'portable checks',tests(portable),file=sys.stderr)
    benchmark(native)
