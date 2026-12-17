"""Matched finite pencil timing, not a general FFT benchmark."""
from axiom_gtc.shared_pencil import P,N,shared_pencil,shared_pencil_optimized,factored_pencil,reference_pencil
import random,time,statistics,csv,sys
r=random.Random(58291)
# Reproduce the random generator state following the oracle pilot.
for _ in range(50):
    x=[[r.randrange(P) for _ in range(N)] for _ in range(4)]
    w=tuple(r.choice((0,r.randrange(P))) for _ in range(3))
wr=csv.writer(sys.stdout);wr.writerow(['active_queries','old_geometry_us','optimized_geometry_us','factored_direct_us','geometry_speedup','direct_vs_old'])
for w in ((1,0,0),(1,2,0),(1,2,3),(12345,67890,101112)):
    x=[[r.randrange(P) for _ in range(N)] for _ in range(4)];expected=reference_pencil(x,w)
    fs=(shared_pencil,shared_pencil_optimized,factored_pencil);samples=[[],[],[]]
    for _ in range(11):
        order=[0,1,2];r.shuffle(order)
        for j in order:
            t=time.perf_counter_ns();y,_=fs[j](x,w);samples[j].append((time.perf_counter_ns()-t)/1000)
            assert y==expected
    a,b,c=map(statistics.median,samples)
    wr.writerow([sum(v!=0 for v in w),round(a,3),round(b,3),round(c,3),round(a/b,3),round(a/c,3)])
