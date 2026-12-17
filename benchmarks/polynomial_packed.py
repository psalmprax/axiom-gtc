"""Seven rotated full Python polynomial multiplication timings."""
import random,time,statistics,csv,sys,itertools
from axiom_gtc import SparsePolynomial as Poly
r=random.Random(63211)
# Reproduce the random generator state of the oracle pilot.
for dim in (1,2,3,4):
    for w in (1,16,128,1024,4096):
        for _ in range(10):
            for j in range(2):
                keys=list(itertools.product(range(4),repeat=dim));r.shuffle(keys)
                for e in keys[:min(12,len(keys))]:r.choice((-1,1));r.getrandbits(w)
wr=csv.writer(sys.stdout);wr.writerow(['family','terms_each','coefficient_bits','sparse_us','packed_us','speedup'])
for dim,side,w in ((1,32,32),(1,128,32),(1,256,256),(1,512,1024),(2,8,32),(2,16,256),(3,5,128),(3,8,32)):
    keys=list(itertools.product(range(side),repeat=dim))
    a,b=[Poly.from_terms(dim,[(e,(r.getrandbits(w)|1)*r.choice((-1,1))) for e in keys]) for _ in range(2)]
    z=a.multiply(b,strategy='sparse');assert a.multiply(b,strategy='packed')==z
    samples=[[],[]]
    for _ in range(7):
        order=[0,1];r.shuffle(order)
        for j in order:
            t=time.perf_counter_ns();v=a.multiply(b,strategy=('sparse','packed')[j]);samples[j].append((time.perf_counter_ns()-t)/1000);assert v==z
    x,y=map(statistics.median,samples);wr.writerow([f'{dim}d',len(keys),w,round(x,3),round(y,3),round(x/y,3)]);sys.stdout.flush()
