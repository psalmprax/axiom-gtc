"""Regression and adversarial controls for the R48 optional paths."""
import unittest,random
from axiom_gtc.r45_projective import Emitter,simulate_lanes,F,kmul,kinv,pmul,pdiv,peval
from axiom_gtc.r48_phase_credit import inverse_exact,inverse_value,phase_inverse_credited,divide_exact,divide_value,multiply_exact_credit
from axiom_gtc.r48_flagless_chart import encode,decode,local_encode
from axiom_gtc.r48_integrated_chart import wire_map
from axiom_gtc.r48_joint_normalization import joint,baseline,transformed_mask
from axiom_gtc.r48_projective_root import scan
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.omega_tower_field import mul

class R48Tests(unittest.TestCase):
 def test_all_tower_inverse_values_and_phases(self):
  r=random.Random(48811)
  for d in (3,6,12):
   xs=list(range(1<<d));a=tuple(range(d));s=tuple(range(d,2*d));b=Emitter()
   y,p,_=simulate_lanes(xs,2*d,inverse_exact(b,d,a,s));self.assertEqual(p,0)
   self.assertTrue(all((z==0 if not x else mul(x,z,d)==1) for x,z in zip(xs,y)))
   b=Emitter();b.cbit=d;cb={i:r.getrandbits(len(xs)) for i in range(d)}
   def g():
    credit=yield from inverse_value(b,d,a,s)
    yield from inverse_exact(b,d,a,s)
    yield from phase_inverse_credited(b,d,a,tuple(range(d)),s,(credit,))
   z,p,_=simulate_lanes(xs,2*d,g(),seed=48812,initial_classical=cb)
   want=sum((sum(((val>>i)&1)*((cb[i]>>k)&1) for i in range(d))%2)<<k for k,val in enumerate(y))
   self.assertEqual(z,xs);self.assertEqual(p,want)
 def test_divide_and_pair(self):
  r=random.Random(48813);a=tuple(range(24));b=tuple(range(24,48));s=tuple(range(48,73));xs=[r.randrange(1<<24)|(r.randrange(1,1<<24)<<24) for _ in range(128)]
  e=Emitter();y,p,c=simulate_lanes(xs,73,divide_exact(e,a,b,s));expected=[kmul(x&((1<<24)-1),kinv(x>>24))|((x>>24)<<24) for x in xs]
  self.assertEqual(y,expected);self.assertEqual(p,0);self.assertEqual(c['CCX'],399)
  e=Emitter()
  def pair():
   credit=yield from divide_value(e,a,b,s)
   yield 'CZ',(0,1),()
   yield from multiply_exact_credit(e,a,b,s,credit)
  z,p,_=simulate_lanes(xs,73,pair(),seed=48814)
  self.assertEqual(z,xs);self.assertEqual(p,sum(((v&1)&((v>>1)&1))<<i for i,v in enumerate(y)))
 def test_map_no_alias(self):
  for m in (3,5,17,35):
   w=wire_map(m);self.assertEqual(len(w),24*m+48);self.assertEqual(len(set(w)),len(w));self.assertLess(max(w),24*m+49)
 def test_flagless_rejects_impossible_head(self):
  with self.assertRaises(ValueError):encode([0],[False]) # i=0 finite zero excluded
  self.assertEqual(decode([0])[:2],([0],[True]))
 def test_small_variable_degree_root(self):
  d=3;m=3;f=Field(d);r=random.Random(48818);xs=[];cb={i:0 for i in range(d*f.order)};want=0
  # Polynomials are evaluated directly for every point, including non-split
  # and lower-degree cases. Exclude all-zero locator as outside promise.
  for k in range(64):
   R=[r.randrange(f.size) for _ in range(m)];D=[r.randrange(f.size) for _ in range(m+1)]
   if not any(D):D[0]=1
   def ev(P,x):
    v=0
    for z in reversed(P):v=f.mul(v,x)^z
    return v
   masks=[r.randrange(f.size) for _ in range(f.order)];xs.append(sum(v<<(i*d) for i,v in enumerate(R+D)))
   for j,mask in enumerate(masks):
    for i in range(d):cb[j*d+i]|=((mask>>i)&1)<<k
    if not ev(D,f.anti[j]):want^=((ev(R,f.anti[j])&mask).bit_count()%2)<<k
  b=Emitter();b.cbit=d*f.order
  y,p,_=simulate_lanes(xs,(2*m+2)*d-1,scan(m,d,b),initial_classical=cb)
  self.assertEqual(y,xs);self.assertEqual(p,want)
 def test_joint_nonmonic_and_masks(self):
  r=random.Random(48819)
  for m in (3,5,17,35):
   for _ in range(5):
    D=[r.randrange(1,4096)]
    for x in r.sample(range(1,4096),m):D=pmul(D,[x,1])
    N=[r.randrange(4096) for _ in range(m)]
    self.assertEqual(baseline(N,D)[0],joint(N,D)[0])
  for _ in range(128):
   x=r.randrange(1,4096);u=r.randrange(1,4096);v=r.randrange(4096);mask=r.randrange(4096)
   self.assertEqual((v&transformed_mask(x,mask,u)).bit_count()%2,(F.mul(v,F.inv(F.mul(x,u)))&mask).bit_count()%2)
  with self.assertRaises(ValueError):joint([1],[1,0,1,0])
if __name__=='__main__':unittest.main()
