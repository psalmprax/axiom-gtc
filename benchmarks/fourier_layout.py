"""Reproduce the finite layout experiment: python benchmarks/fourier_layout.py."""
from axiom_gtc.fourier_lab import multiply
import random,time,statistics,csv,sys
r=random.Random(58231)
wr=csv.writer(sys.stdout);wr.writerow(['bits','python_us','radix_us','grid_us','radix_over_grid'])
for w in (512,2048,8192,32768,65536):
    x=r.getrandbits(w)|(1<<(w-1));y=r.getrandbits(w)|(1<<(w-1));z=x*y
    fs=[lambda:x*y,lambda:multiply(x,y),lambda:multiply(x,y,grid=True)]
    samples=[[],[],[]]
    for _ in range(5):
        order=[0,1,2];r.shuffle(order)
        for j in order:
            t=time.perf_counter_ns();a=fs[j]();samples[j].append((time.perf_counter_ns()-t)/1000)
            assert a==z
    a,b,c=map(statistics.median,samples)
    wr.writerow([w,round(a,3),round(b,3),round(c,3),round(b/c,3)])
    sys.stdout.flush()
