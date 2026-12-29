import itertools,random,unittest
from axiom_gtc.r46_convolution import convolution_tensor,tensor_apply,reference,convolution_cost,convolution_gates,convolution_cleanup
from axiom_gtc.r46_trace_dual_phase import (_overlap_term,residue_value, root_sum_reference, residue_phase_gates,residue_phase_dual_gates, input_masks,admit_masks,highest_mask_degree_coefficient,phase_cost)
from axiom_gtc.r46_transfer_tree import Tree
from axiom_gtc.r45_projective import F,pmul,synthesize,trim,simulate_lanes,Emitter
from axiom_gtc.r42_syndrome_character import dual_tables,trace


def pack(v,d):return sum(x<<(d*i) for i,x in enumerate(v))

class TestTransfer(unittest.TestCase):
 def test_convolution_basis_and_cleanup(self):
  rng=random.Random(4671)
  for d,a,b in [(12,2,3),(24,2,2)]:
   T=convolution_tensor(d,a,b);n=a+b-1
   for i in range(d*a):
    for j in range(d*b):
     A=[0]*a;B=[0]*b;A[i//d]=1<<(i%d);B[j//d]=1<<(j%d)
     self.assertEqual(tensor_apply(T,1<<i,1<<j),pack(reference(d,A,B),d))
   left=range(d*a);right=range(d*a,d*(a+b));target=range(d*(a+b),d*(a+b+n));width=d*(a+b+n)
   inputs=[rng.getrandbits(d*(a+b)) for _ in range(16)]
   out,phase,c=simulate_lanes(inputs,width,itertools.chain(convolution_gates(d,a,b,left,right,target),convolution_cleanup(d,a,b,left,right,target,Emitter())))
   self.assertEqual(out,inputs);self.assertEqual(phase,0);self.assertEqual(c['CCX'],convolution_cost(d,a,b)['compute_ccx'])
   with self.assertRaises(ValueError):list(convolution_gates(d,a,b,left,right,left))
 def test_overlapping_parity_frame_exhaustive(self):
  src=tuple(range(4));dst=(4,5);cases=list(range(64))
  for a in range(1,16):
   for b in range(1,16):
    for c in range(1,4):
     y,phase,_=simulate_lanes(cases,6,_overlap_term(a,b,c,src,dst))
     expected=[x^((c<<4) if (a&x).bit_count()&1 and (b&x).bit_count()&1 else 0) for x in cases]
     self.assertEqual(y,expected);self.assertEqual(0,phase)
 def test_trace_and_mask_refusal(self):
  rng=random.Random(4672);fw,_=dual_tables(12);m=5;inputs=[];cb={i:0 for i in range(12*6)};want=0
  for lane in range(8):
   xs=rng.sample(list(F.anti[:F.order]),m);D=[1]
   for x in xs:D=pmul(D,[x,1])
   N=[rng.randrange(4096) for _ in range(m)];W=[rng.randrange(4096) for _ in range(6)];W[-1]=1;v=residue_value(N,D,W)
   self.assertEqual(v,root_sum_reference(N,D,W));inputs.append(pack(N+D[:-1],12));want|=trace(v,F)<<lane
   for k,w in enumerate(W):
    for b in range(12):cb[12*k+b]|=((fw[w]>>b)&1)<<lane
  for emit in (residue_phase_gates,residue_phase_dual_gates):
   y,phase,_=simulate_lanes(inputs,24*m,emit(m,m),initial_classical=cb);self.assertEqual(y,inputs);self.assertEqual(phase,want)
  self.assertEqual(admit_masks(m,m,input_masks(m,W)),tuple(W));self.assertIsNone(admit_masks(m,m-1,input_masks(m,W)))
  masks=[rng.randrange(4096) for _ in range(4095)];self.assertTrue(highest_mask_degree_coefficient(m,masks));self.assertIsNone(admit_masks(m,m,masks))
  with self.assertRaises(ValueError):list(residue_phase_gates(m,m+1))
 def test_tree_actual_compute_and_measured_cleanup(self):
  rng=random.Random(4673);m=8;heads=[tuple(rng.getrandbits(24) for _ in range(m)) for _ in range(8)]
  for mode,cutoff in [('direct',m),('direct',1),('strassen',1)]:
   t=Tree(m);v=t.synth(heads[0],mode,cutoff);self.assertEqual([trim(x.coeff) for x in v],list(synthesize(heads[0],[False]*m)))
   w=tuple(q for p in v for q in p.wires);cb={i:0 for i in range(len(w))};inputs=[];want=0
   for lane,h in enumerate(heads):
    tt=Tree(m);v2=tt.synth(h,mode,cutoff);self.assertEqual(tt.cost(),t.cost());self.assertEqual([trim(x.coeff) for x in v2],list(synthesize(h,[False]*m)))
    mask=rng.getrandbits(len(w));value=pack(v2[0].coeff+v2[1].coeff,12);want|=((value&mask).bit_count()&1)<<lane;inputs.append(pack(h,24))
    for i in range(len(w)):cb[i]|=((mask>>i)&1)<<lane
   b=Emitter();b.cbit=len(w);phase=(('PZ',(q,),(i,)) for i,q in enumerate(w));y,z,c=simulate_lanes(inputs,t.width,itertools.chain(t.compute(),phase,t.cleanup(b)),initial_classical=cb)
   self.assertEqual(y,inputs);self.assertEqual(z,want);self.assertEqual(c['CCX'],t.cost()['compute_ccx'])

if __name__=='__main__':unittest.main()
