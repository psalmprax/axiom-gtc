"""Three-arm scalar ABI benchmark. Usage: python benchmarks/scalar_signed_sparse.py candidate.so

Inputs prepacked; timing includes ABI and output publication, not decoding.
"""
import ctypes as C,random,time,statistics,csv,sys
from pathlib import Path
S=C.c_size_t;P=C.c_char_p
lib=C.CDLL(str(Path(sys.argv[1]).resolve())); f=[lib.gtc_mul_integer_limited,lib.gtc_mul_integer_sparse_limited,lib.gtc_mul_integer_signed_sparse_limited]
for fn in f:fn.argtypes=[P,S,P,S,S,S,S,C.c_void_p,S,C.POINTER(S)];fn.restype=C.c_int
def pack(x):return bytes([x<0])+abs(x).to_bytes((x.bit_length()+7)//8,'little')
def make(w,family,rng):
 if family=='ones':return (1<<w)-1
 if family=='near':return (1<<w)-(1<<rng.randrange(w//4,w//2))
 if family=='runs4':
  return sum(((1<<(w//8))-1)<<(w-w//8-i*w//4) for i in range(4))
 if family=='sparse1':return 1<<(w-1)
 if family=='sparse8':return (1<<(w-1))|sum(1<<p for p in rng.sample(range(w-1),7))
 return (1<<(w-1))|rng.getrandbits(w-1)
rng=random.Random(93850);writer=csv.writer(sys.stdout);writer.writerow(['width','family','ordinary_us','sparse_us','signed_us','vs_ordinary','vs_sparse','reps'])
for width in (4096,16384,65536,262144,1048576):
 for family in ('ones','near','runs4','sparse1','sparse8','random'):
  pairs=[]
  for i in range(4):
   x=make(width,family,rng);y=(1<<(width-1))|rng.getrandbits(width-1);x=-x if i%2 else x
   if i%2:x,y=y,x
   pairs.append((pack(x),pack(y),pack(x*y)))
  cap=1+(2*width+7)//8; out=C.create_string_buffer(cap);written=S();lim=64*1024**2
  def run(j,i):
   a,b,z=pairs[i%4];assert f[j](a,len(a),b,len(b),2*width,lim,lim,out,cap,C.byref(written))==0
  for j in range(3):
   for i in range(4):run(j,i);assert out.raw[:written.value]==pairs[i][2]
  reps=[]
  for j in range(3):
   t=time.perf_counter_ns();run(j,0);elapsed=time.perf_counter_ns()-t;reps.append(max(3,min(4000,int(4e6/elapsed))))
  s=[[],[],[]]
  for r in range(9):
   order=[0,1,2];rng.shuffle(order)
   for j in order:
    t=time.perf_counter_ns()
    for i in range(reps[j]):run(j,i)
    s[j].append((time.perf_counter_ns()-t)/reps[j]/1000)
    assert out.raw[:written.value]==pairs[(reps[j]-1)%4][2]
  a,b,c=map(statistics.median,s);writer.writerow([width,family,round(a,3),round(b,3),round(c,3),round(a/c,3),round(b/c,3),'/'.join(map(str,reps))]);sys.stdout.flush()
