import itertools,random,unittest
from axiom_gtc.r49_normalizer import *
from axiom_gtc.r45_projective import simulate_lanes,pmul
from axiom_gtc.r48_joint_normalization import baseline,joint

class Tests(unittest.TestCase):
 def test_projective_normalization_and_inverse(self):
  rng=random.Random(491)
  for m in (3,5,9):
   x=[];want=[]
   for _ in range(12):
    D=[rng.randrange(1,4096)]
    for r in rng.sample(range(1,4096),m):D=pmul(D,[r,1])
    try:generic_profile(D)
    except ValueError:continue
    N=[rng.randrange(4096) for _ in range(m)];R,_=baseline(N,D);J,_=joint(N,D);self.assertEqual(R,J);R+= [0]*(m-len(R))
    x.append(sum(v<<(12*i) for i,v in enumerate(D+N)));want.append(sum(v<<(12*i) for i,v in enumerate(D+R)))
   for opts in (dict(interpolated=False),dict(interpolated=True),dict(series=True),dict(series=True,direct_series=True)):
    y,p,_=simulate_lanes(x,Workspace(m).width,gates(m,Emitter(),**opts),seed=44);self.assertEqual(y,want);self.assertEqual(p,0)
    z,p,_=simulate_lanes(y,Workspace(m).width,gates(m,Emitter(),True,**opts),seed=45);self.assertEqual(z,x);self.assertEqual(p,0)
   b=Emitter();p=12*(m+1);q=p+13;phase=sum((((v>>p)&1)&((v>>q)&1))<<i for i,v in enumerate(want));opts=dict(series=True,direct_series=True,defer_cleanup=True)
   z,ph,_=simulate_lanes(x,Workspace(m).width,itertools.chain(gates(m,b,**opts),[ ('CZ',(p,q),()) ],gates(m,b,True,**opts)),seed=46);self.assertEqual(z,x);self.assertEqual(ph,phase);self.assertEqual(b.bezout_debts,[])
 def test_exceptional_and_ports(self):
  D=pmul(pmul([2,1],[2,1]),[3,1])
  with self.assertRaises(ValueError):generic_profile(D)
  with self.assertRaises(ValueError):list(gates(4,Emitter()))
  with self.assertRaises(ValueError):list(gates(3,Emitter(),True,defer_cleanup=True))
  with self.assertRaises(ValueError):list(gates(3,Emitter(),direct_series=True))
  w=synthesis_wire_map(35);self.assertEqual(len(w),876);self.assertEqual(len(set(w)),876);self.assertLess(max(w),889)
if __name__=='__main__':unittest.main()
