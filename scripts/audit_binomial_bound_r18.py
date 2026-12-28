"""Independent executable witnesses across all seven abelian order-32 group types."""
from random import Random
from collections import Counter
import json
from pathlib import Path
from axiom_gtc.binomial_bicycle_bound import *
from axiom_gtc.sparse_geometry_qec import span_basis,reduce_word
GROUPS=((32,),(16,2),(8,4),(8,2,2),(4,4,2),(4,2,2,2),(2,2,2,2,2))
def main():
    out={};rng=Random(180061)
    for f in GROUPS:
        cnt=Counter();sample=[]
        for i in range(512):
            a=1|(1<<rng.randrange(1,32));b=sum(1<<q for q in rng.sample(range(32),rng.choice((2,4))))
            sx,sz=group_css_rows(f,a,b);k=64-len(sx)-len(sz);cnt['draws']+=1
            if not k:continue
            cnt['positive_k']+=1;q=binomial_witness(f,a,b);w=q['witness']
            assert q['logical']==k and all(not (w&z).bit_count()&1 for z in sz) and reduce_word(w,span_basis(sx))
            assert q['order']*q['cycles']==32 and q['cycles']>=k//2
            cnt['k12']+=k==12
            if k==12:
                assert q['logical_bound']<=4
                if len(sample)<8:sample.append({'a':a,'b':b,**q})
        out[str(f)]={'counts':dict(cnt),'examples':sample}
    p=Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r18-fault-geometry/binomial-bound.json'
    p.write_text(json.dumps({'theorem':weight_six_no_go_64_12(),'crosschecks':out},indent=2)+'\n')
    print({k:v['counts'] for k,v in out.items()},flush=True)
if __name__=='__main__':main()
