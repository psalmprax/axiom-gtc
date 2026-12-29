"""Exact local zero-chart selector proofs and independent rational controls."""
import itertools,random,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from axiom_gtc.r45_projective import Emitter,chart,direct_error_values
from axiom_gtc.r46_zerochart import (conditional_swap,measured_selector,
    pack_heads,unpack_heads,packing_bound,chart_error_values,euclidean_pade)
from benchmark_r46_zerochart import synd,force_chart,run

def local_out(bits,gates,transcript):
    phase=0;cb={}
    for o,q,c in gates:
        if o=='X':bits^=1<<q[0]
        elif o=='CX':bits^=((bits>>q[0])&1)<<q[1]
        elif o=='CCX':bits^=(((bits>>q[0])&(bits>>q[1]))&1)<<q[2]
        elif o=='HMR':
            x,=q;b,=c;v=(transcript>>b)&1
            phase^=v&((bits>>x)&1);bits&=~(1<<x);cb[b]=v
        elif o=='PCZ':phase^=(sum(cb[b] for b in c)&1)&((bits>>q[0])&(bits>>q[1])&1)
        else:raise ValueError(o)
    return bits,phase

class ZeroChartTests(unittest.TestCase):
    def test_all_local_signed_branches(self):
        a,b=tuple(range(4)),tuple(range(4,8));flag=8;s=(9,10);em=Emitter()
        forward=tuple(measured_selector(a,flag,s,em))+tuple(conditional_swap(a,b,flag))
        reverse=tuple(conditional_swap(a,b,flag))+tuple(measured_selector(a,flag,s,em,True))
        self.assertEqual(em.cbit,5)
        for n,d in itertools.product(range(16),repeat=2):
            if not (n or d):continue
            state=n|(d<<4);wanted=(d|256) if n==0 else state
            for m in range(32):
                y,p=local_out(state,forward,m)
                self.assertEqual((y,p),(wanted,0))
                z,p=local_out(y,reverse,m)
                self.assertEqual((z,p),(state,0))

    def test_packed_radix_no_alias(self):
        seen=set()
        for ds in itertools.product(range(17),repeat=3):
            h=[d if d<16 else 0 for d in ds];f=[int(d==16) for d in ds]
            r=pack_heads(h,f,4)
            self.assertNotIn(r,seen);seen.add(r)
            self.assertEqual(unpack_heads(r,3,4),(h,f))
        self.assertEqual(len(seen),17**3)
        self.assertEqual(packing_bound(35).bit_length(),841)
        with self.assertRaises(ValueError):pack_heads([1],[1])

    def test_adversarial_valid_word_synthesis_failure_and_repair(self):
        rng=random.Random(464689);e=force_chart(rng,17)
        s=synd(e);y=chart(s);self.assertEqual(y[:17],[0]*17)
        old,*_=direct_error_values(s,True);self.assertNotEqual(old,e)
        out,N,D,_=chart_error_values(y);self.assertEqual(out,e)
        n,d,_=euclidean_pade(s);self.assertEqual((n,d),(N,D));self.assertEqual(len(d),36)

    def test_actual_small_node_stream(self):
        for measured in (False,True):
            rows=[({},0),({1:13},0),({1:3,2:7},0)]
            r=run(rows,m=2,seed=464690,measured=measured)
            self.assertEqual((r['lanes'],r['phase_errors'],r['restoration_errors']),(3,0,0))

if __name__=='__main__':unittest.main()
