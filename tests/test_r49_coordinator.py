"""Defined input scope, runtime mask arithmetic and compact complete phase."""
import unittest,random
from axiom_gtc.r45_projective import F,Emitter,simulate_lanes,peval
from axiom_gtc.r49_direct_projective_phase import root_ratio_mark
from axiom_gtc.r49_normalized_phase import anchors,interpolation_forms,dual_tables
from axiom_gtc.r49_integrated_normalizer import decoder
from scripts.benchmark_r49_integrated_normalizer import panel

class R49Coordinator(unittest.TestCase):
 def test_runtime_ratio(self):
  r=random.Random(49423)
  for scale in (1,1243,4095):
   xs=[];cb={i:0 for i in range(12)};want=0
   for i in range(128):
    q=0 if i%2==0 else r.randrange(1,4096);a=r.randrange(4096);b=0 if i%11==0 else r.randrange(4096);mask=0 if i%7==0 else r.randrange(4096)
    xs.append(q|(a<<12)|(b<<24))
    for j in range(12):cb[j]|=((mask>>j)&1)<<i
    v=F.mul(scale,F.mul(a,F.inv(b))) if b and not q else 0
    want|=((v&mask).bit_count()%2)<<i
   em=Emitter();em.cbit=12
   y,p,c=simulate_lanes(xs,61,root_ratio_mark(em,tuple(range(12)),tuple(range(12,24)),tuple(range(24,36)),tuple(range(36,61)),tuple(range(12)),scale),initial_classical=cb)
   self.assertEqual(y,xs);self.assertEqual(p,want);self.assertEqual(c['CCX'],113)
 def test_character_exact_at_all_anchors(self):
  r=random.Random(49424)
  for m in (3,17,35):
   xs=anchors(m);forms=interpolation_forms(m);mask=[r.randrange(4096) for _ in xs];coeff=0
   self.assertEqual(len(set(xs)),2*m)
   for j,v in enumerate(mask):
    for b in range(12):
     if v>>b&1:coeff^=forms[12*j+b]
   u=[coeff>>(12*i)&4095 for i in range(2*m)];fw,_=dual_tables(12)
   self.assertTrue(all(fw[F.mul(x,peval(u,x))]==v for x,v in zip(xs,mask)))
 def test_raw_masks_small_coherent(self):
  xs,want,cb,_=panel(3,8,494625)
  for character in (False,True):
   b=Emitter();b.cbit=4095*12
   y,p,c=simulate_lanes(xs,121,decoder(3,b,character=character),seed=494626,initial_classical=cb)
   self.assertEqual(y,xs);self.assertEqual(p,want)
   if character:self.assertGreater(c['BIT_INVERT'],0)
 def test_classical_controls_restore(self):
  b=Emitter();g=(('BIT_STORE0',(),(4,)),('BIT_INVERT',(),(4,0)),('PZ',(0,),(4,)),('BIT_INVERT',(),(4,0)))
  y,p,_=simulate_lanes([0,1,1,0],1,g,initial_classical={0:0b0110})
  self.assertEqual(y,[0,1,1,0]);self.assertEqual(p,0b0110)
if __name__=='__main__':unittest.main()
