"""Exact dual coefficients, exhaustive small complete dynamically weighted oracle."""
import itertools,random,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from benchmark_r49_runtime_oracle import multiply
from axiom_gtc.r49_runtime_oracle import dual_root_phase,dual_controls
from axiom_gtc.r39plus_runtime_root import lift
from axiom_gtc.r42_packed_bank import _chart,_advance
from axiom_gtc.r43_bidirectional_bank import transcript,packed,pad,layout
from axiom_gtc.r41_series_transcript import Field
from axiom_gtc.r45_projective import Emitter,simulate_lanes

class RuntimeOracleTest(unittest.TestCase):
    def test_exact_dual_basis(self):
        for i,j,k in itertools.product(range(12),repeat=3):
            self.assertEqual((dual_controls(12)[i][j]>>k)&1,(multiply(1<<j,1<<i)>>k)&1)
    def test_small_every_legal_runtime_mask_oracle(self):
        n=4;d=3;f=Field(d);rng=random.Random(494930);inputs=[];masks=[];expected=0
        for w in range(3):
            for js in itertools.combinations(range(7),w):
                for es in itertools.product(range(1,8),repeat=w):
                    s=[0]*n
                    for j,e in zip(js,es):
                        for i in range(n):s[i]^=f.mul(e,f.power(f.primitive,(i+1)*j))
                    inputs.append(sum(v<<(i*d) for i,v in enumerate(s)))
                    mask=[rng.randrange(8) for j in range(7)];masks.append(mask)
                    expected|=(sum((e&mask[j]).bit_count() for j,e in zip(js,es))%2)<<(len(inputs)-1)
        self.assertEqual(len(set(inputs)),1079)
        cb={j*d+i:sum(((mask[j]>>i)&1)<<l for l,mask in enumerate(masks)) for j in range(7) for i in range(d)}
        F=tuple(transcript(n,d))+tuple(packed(n,d))+tuple(pad(n,d));b=Emitter();b.cbit=21
        def gates():
            yield from lift(F)
            for j in range(7):
                chart=tuple(_chart(n,d,n//2,f.anti[j],True))
                yield from lift(chart);yield from dual_root_phase(n,d,n//2,b,tuple(range(d*j,d*(j+1))))
                yield from lift(chart[::-1]);yield from lift(_advance(n,d,n//2))
            yield from lift(F[::-1])
        out,p,c=simulate_lanes(inputs,layout(n,d)[-1],gates(),seed=494931,initial_classical=cb)
        self.assertEqual(out,inputs);self.assertEqual(p,expected)
    def test_all_local_GF8_products_and_masks(self):
        # Exhaust every P,Q,D word and all runtime masks, including inv(0).
        # This is local arithmetic, not a promised decoder input when Q=D=0.
        n=4;d=3;t=2;f=Field(d);inputs=[];masks=[];want=0
        for P,Q,D,M in itertools.product(range(8),repeat=4):
            inputs.append(P|(Q<<6)|(D<<9));masks.append(M)
            want|=(int(Q==0)*((f.mul(P,f.inv(D))&M).bit_count()%2))<<(len(inputs)-1)
        cb={j:sum(((m>>j)&1)<<i for i,m in enumerate(masks)) for j in range(3)}
        b=Emitter();b.cbit=3
        out,p,c=simulate_lanes(inputs,layout(n,d)[-1],dual_root_phase(n,d,t,b,tuple(range(3))),seed=494932,initial_classical=cb)
        self.assertEqual(out,inputs);self.assertEqual(p,want)
if __name__=='__main__':unittest.main()
