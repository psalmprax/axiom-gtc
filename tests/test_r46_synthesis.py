from random import Random
import unittest
from axiom_gtc.r45_projective import Emitter,simulate_lanes,F,pmul,pdiv,kappa
from axiom_gtc.r46_synthesis import promised_reference,layout,synth_gates,quotient_projected_tensor

class SynthesisTests(unittest.TestCase):
 def panel(self,m):
  rng=Random(469+m);xs=[];ys=[];N,D,_=layout(m)
  for _ in range(24):
   heads=[rng.randrange(1<<24) for _ in range(m)];c=rng.randrange(1<<24);n,d=promised_reference(heads,c)
   xs.append(sum(h<<(24*j) for j,h in enumerate(heads))|(c<<(24*m)))
   y=(c>>12)<<(24*m+12)
   for words,vals in ((N,n),(D,d)):
    for w,v in zip(words,vals):
     for j,q in enumerate(w):y|=((v>>j)&1)<<q
   ys.append(y)
  return xs,ys
 def test_standalone_routes_values_phase_inverse(self):
  for m in (1,2,3,5):
   xs,ys=self.panel(m)
   for opt in (False,True):
    b=Emitter();y,p,f=simulate_lanes(xs,24*m+49,synth_gates(m,b,optimized=opt),seed=4651)
    self.assertEqual(y,ys);self.assertEqual(p,0)
    z,p,r=simulate_lanes(y,24*m+49,synth_gates(m,b,True,optimized=opt),seed=4652)
    self.assertEqual(z,xs);self.assertEqual(p,0)
 def test_debt_route_signed_marker_and_complete_ledger(self):
  for m in (1,2,3,5):
   xs,ys=self.panel(m);N,D,_=layout(m);q=N[0][0];v=D[-1][1]
   b=Emitter();debt={};y,p,f=simulate_lanes(xs,24*m+49,synth_gates(m,b,optimized=True,debt=debt),seed=4653)
   self.assertEqual(y,ys);self.assertEqual(set(debt),set(range(m)))
   self.assertEqual(sum(map(len,debt.values())),24*m)
   with self.assertRaises(ValueError):list(synth_gates(m,Emitter(),True,optimized=True,debt=debt))
   b=Emitter();debt={}
   def g():
    yield from synth_gates(m,b,optimized=True,debt=debt)
    yield 'CZ',(q,v),()
    yield from synth_gates(m,b,True,optimized=True,debt=debt)
   z,p,co=simulate_lanes(xs,24*m+49,g(),seed=4653)
   want=sum((((y>>q)&1)&((y>>v)&1))<<i for i,y in enumerate(ys))
   self.assertEqual(z,xs);self.assertEqual(p,want);self.assertEqual(debt,{})
 def test_projected_quotient_tensor_independent_scalar_basis(self):
  for k,i in ((1,0),(2,3),(5,7)):
   terms,cols=quotient_projected_tensor(k,i)
   for a in range(24):
    P=[(1<<a)&4095,(1<<a)>>12]
    for b in range(12*(k+1)):
     D=[0]*(k+1);D[b//12]=1<<(b%12)
     Q,R=pdiv(pmul(P,D),[kappa(i),1,1]);want=sum(x<<(12*j) for j,x in enumerate(Q))
     result=0
     for u,v,w in terms:
      if u>>a&1 and v>>b&1:result^=w
     rr=sum(x<<(12*j) for j,x in enumerate(R))
     for j,c in enumerate(cols):
      if rr>>j&1:result^=c
     self.assertEqual(result,want)
 def test_promise_refusals(self):
  with self.assertRaises(ValueError):promised_reference([1],1<<12)
  with self.assertRaises(ValueError):promised_reference([1,0],1)
  with self.assertRaises(ValueError):list(synth_gates(2,Emitter(),True,optimized=True,debt={}))
  with self.assertRaises(ValueError):list(synth_gates(2,Emitter(),debt={}))
if __name__=='__main__':unittest.main()
