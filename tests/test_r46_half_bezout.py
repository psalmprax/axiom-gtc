import itertools,random,unittest
from axiom_gtc.r46_half_bezout import *
from axiom_gtc.r46_half_bezout import _load_inverse,_clear_inverse,_interpolated_update
from axiom_gtc.r45_projective import simulate_lanes,peval,pmod,pinv

class Tests(unittest.TestCase):
 def test_compact_inverse_all_field_inputs(self):
  L=layout(3,True,True,True)
  for start in range(0,4096,64):
   x=list(range(start,start+64));b=Emitter()
   g=list(_load_inverse(b,L,0));y,phase,_=simulate_lanes(x,L.width,g,seed=start+1)
   self.assertEqual(phase,0)
   for v,o in zip(x,y):self.assertEqual(o,v|(F.inv(v)<<(12*L.ci)))
   z,phase,_=simulate_lanes(y,L.width,_clear_inverse(Emitter(),L,0),seed=start+2)
   self.assertEqual(z,x);self.assertEqual(phase,0)
 def test_interpolated_dirty_targets(self):
  rng=random.Random(44)
  for n in (4,8,16):
   cases=[];refs=[]
   for _ in range(24):
    a=[rng.randrange(4096) for i in range(2)];v=[rng.randrange(4096) for i in range(n)];t=[rng.randrange(4096) for i in range(n)]
    r=padd(t,pmul(a,v)[:n]);cases.append(sum(c<<(12*i) for i,c in enumerate(a+v+t)));refs.append(sum(c<<(12*i) for i,c in enumerate(a+v+r)))
   y,phase,c=simulate_lanes(cases,12*(2+2*n),_interpolated_update(0,1,range(2,2+n),range(2+n,2+2*n)))
   self.assertEqual(refs,y);self.assertEqual(phase,0);self.assertLessEqual(c['CCX'],42*(n+1))
 def test_chart_and_deferred_cleanup(self):
  rng=random.Random(45)
  for m in (3,5,9):
   inputs=[];refs=[]
   for _ in range(12):
    D=[1]
    for x in rng.sample(range(1,4096),m):D=pmul(D,[x,1])
    try:p,q,_=bezout_reference(D)
    except ValueError:continue
    a,b=split_locator(D);self.assertEqual(trim(padd(pmul(a,p),pmul(b,q))),[1])
    C=[0]*(2*max(len(p),len(q))+1)
    for i,v in enumerate(p):C[2*i+1]=F.square(v)
    for i,v in enumerate(q):C[2*i]=F.square(v)
    der=[D[j] if j&1 else 0 for j in range(1,len(D))]
    self.assertEqual(pmod(pmul(C,der),D),[1])
    inputs.append(sum(v<<(12*i) for i,v in enumerate(D[:-1]))|sum(rng.randrange(4096)<<(12*(m+i)) for i in range(m)));refs.append((p,q))
   L=layout(m,True,True,True);opts=dict(interpolated=True,compact=True)
   y,phase,_=simulate_lanes(inputs,L.width,gates(m,Emitter(),**opts));self.assertEqual(phase,0)
   for v,(p,q) in zip(y,refs):self.assertEqual((trim(read_words(v,L.p)),trim(read_words(v,L.q))),(p,q))
   B=Emitter();events=itertools.chain(gates(m,B,**opts,defer_cleanup=True),gates(m,B,True,**opts,defer_cleanup=True));z,phase,_=simulate_lanes(inputs,L.width,events)
   self.assertEqual(z,inputs);self.assertEqual(phase,0);self.assertEqual(B.bezout_debts,[])
 def test_invalid_and_residue_identity(self):
  D=pmul(pmul([2,1],[2,1]),[3,1])
  with self.assertRaises(ValueError):bezout_reference(D)
  with self.assertRaises(ValueError):list(gates(3,Emitter(),True,defer_cleanup=True))
  rng=random.Random(46)
  for m in (3,5,17,35):
   roots=rng.sample(range(1,4096),m);D=[1]
   for x in roots:D=pmul(D,[x,1])
   der=[D[j] if j&1 else 0 for j in range(1,len(D))]
   N=[rng.randrange(4096) for _ in range(m)];W=[rng.randrange(4096) for _ in range(2*m+1)]
   R=pmod(pmul(N,W),D);coef=R[m-1] if len(R)==m else 0
   ref=0
   for x in roots:ref^=F.mul(F.mul(peval(N,x),peval(W,x)),F.inv(peval(der,x)))
   self.assertEqual(coef,ref)
if __name__=='__main__':unittest.main()
