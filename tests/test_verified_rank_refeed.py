from random import Random
import unittest
from axiom_gtc.omega_tower_field import tensor
from axiom_gtc.verified_rank_refeed import refine, verify, projector
from axiom_gtc.r45_projective import Emitter, simulate_lanes, kmul, F
from axiom_gtc.r42_syndrome_character import dual_tables

class RankRefinementTests(unittest.TestCase):
    def test_controls_and_bounded_plateau(self):
        for d,rank in [(2,3),(3,6),(6,15),(12,42)]:
            t,receipt=refine(d,hyperplane_cap=256)
            assert len(t)==rank and verify(t,d)
            assert receipt['plateau'] and not receipt['rounds'][-1]['accepted']
            assert receipt['rounds'][0]['left_directions']==(1<<d)-1
        assert receipt['rounds'][0]['complete_right_kernels']==49

    def test_redundant_candidate_is_reduced_and_refed(self):
        t=tensor(3)
        redundant=t+(t[0],t[0])
        out,receipt=refine(3,initial=redundant)
        assert len(out)==6 and verify(out,3)
        assert [r['accepted'] for r in receipt['rounds']]==[True,False]
        assert receipt['initial_rank']==8 and receipt['plateau']

    def test_mutation_and_invalid_input_refused(self):
        t=list(tensor(12))
        a,b,c=t[0];t[0]=(a,b,c^1)
        assert not verify(t,12)
        with self.assertRaises(ValueError):
            refine(12,initial=t)
        with self.assertRaises(ValueError):
            projector(t)
        with self.assertRaises(ValueError):
            refine(12,max_rounds=0)

    def test_actual_native_projection(self):
        t,r=refine(12,hyperplane_cap=256)
        rng=Random(6012); xs=[rng.randrange(1<<60) for _ in range(128)]
        masks=[rng.randrange(1<<24) for _ in xs];masks[:3]=[0,1,(1<<24)-1]
        cb={j:sum(((m>>j)&1)<<i for i,m in enumerate(masks)) for j in range(24)}
        a=tuple(range(24));b=tuple(range(24,48));target=tuple(range(48,60))
        out,phase,count=simulate_lanes(xs,61,projector(t)(Emitter(),a,b,target,tuple(range(24)),60),initial_classical=cb)
        _,rv=dual_tables(12)
        expected=[]
        for x,m in zip(xs,masks):
            prod=kmul(x&((1<<24)-1),(x>>24)&((1<<24)-1))
            y=F.mul(rv[m&4095],prod&4095)^F.mul(rv[m>>12],prod>>12)
            expected.append(x^(y<<48))
        assert out==expected and phase==0 and count['CCX']==2*len(t)
        assert 'HMR' not in count
