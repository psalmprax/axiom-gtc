"""Paired scalar ABI benchmark. Usage: python benchmarks/scalar_sparse.py candidate.so

Inputs prepacked, timings include ABI and output publication, not decoding.
k=0 means random full-width input. Use a library supporting sparse ABI.
"""
import ctypes as C,random,time,statistics,csv,sys
from pathlib import Path
S=C.c_size_t;P=C.c_char_p
lib=C.CDLL(str(Path(sys.argv[1]).resolve())); f=[lib.gtc_mul_integer_limited,lib.gtc_mul_integer_sparse_limited]
for fn in f:fn.argtypes=[P,S,P,S,S,S,S,C.c_void_p,S,C.POINTER(S)];fn.restype=C.c_int
def pack(x):return bytes([x<0])+abs(x).to_bytes((x.bit_length()+7)//8,'little')
rng=random.Random(93850);writer=csv.writer(sys.stdout);writer.writerow(['width','set_bits','baseline_us','sparse_us','speedup','reps'])
for width in (1024,4096,16384,65536,262144,1048576):
 for k in (1,2,4,8,16,32,0):
  pairs=[]
  for i in range(4):
   x=(1<<(width-1))|(sum(1<<p for p in rng.sample(range(width-1),k-1)) if k else rng.getrandbits(width-1));y=(1<<(width-1))|rng.getrandbits(width-1);x=-x if i%2 else x
   pairs.append((pack(x),pack(y),pack(x*y)))
  cap=1+(2*width+7)//8; out=C.create_string_buffer(cap);written=S();lim=64*1024**2
  def run(j,i):
   a,b,z=pairs[i%4];assert f[j](a,len(a),b,len(b),2*width,lim,lim,out,cap,C.byref(written))==0
  for j in range(2):
   for i in range(4):run(j,i);assert out.raw[:written.value]==pairs[i][2]
  t=time.perf_counter_ns();run(0,0);elapsed=time.perf_counter_ns()-t; reps=max(1,min(3000,int(2e6/elapsed)));s=[[],[]]
  for r in range(7):
   order=[0,1];rng.shuffle(order)
   for j in order:
    t=time.perf_counter_ns()
    for i in range(reps):run(j,i)
    s[j].append((time.perf_counter_ns()-t)/reps/1000)
    assert out.raw[:written.value]==pairs[(reps-1)%4][2]
  a,b=map(statistics.median,s);writer.writerow([width,k,round(a,3),round(b,3),round(a/b,3),reps]);sys.stdout.flush()
