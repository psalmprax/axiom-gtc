"""Bounded weight-six search outside the scalar two-block obstruction."""
from collections import Counter
from itertools import product
from random import Random
from pathlib import Path
import json,time
from axiom_gtc.lifted_product_qec import *
from axiom_gtc.sparse_geometry_qec import distance_certificate,exact_distance_through,span_basis,reduce_word
from axiom_gtc.css_code_sector import rank

def main():
    rng=Random(180182);groups=((8,),(4,2),(2,2,2));cnt=Counter();seen=set();finalists=[];best=[];t0=time.monotonic()
    weights=[w for w in product(range(4),repeat=4) if all(1<=sum(w[i] for i in ids)<=3 for ids in ((0,1),(2,3),(0,2),(1,3))) and sum(w)>=4]
    for g in groups:
        for i in range(18000):
            # Include shared polynomial factors, sparse monomials and random
            # row/column-limited matrices; each original check weight <=6.
            def draw():
                w=rng.choice(weights)
                v=[sum(1<<j for j in rng.sample(range(8),k)) for k in w]
                if i%4==0:
                    shift=rng.randrange(1,8)
                    # All binomial entries share a displacement, increasing
                    # the chance of common rank defects without fixing k.
                    from axiom_gtc.binomial_bicycle_bound import abelian_tables
                    add,_=abelian_tables(g)
                    for j,k in enumerate(w):
                        if k==2:
                            x=rng.randrange(8);v[j]=(1<<x)|(1<<add[x][shift])
                return tuple(v)
            A,B=draw(),draw();cnt['draws']+=1
            if (g,A,B) in seen:continue
            seen.add((g,A,B));sx,sz=lifted_product_rows(g,A,B)
            if max(map(int.bit_count,sx+sz))>6:raise AssertionError("weight budget")
            rx,rz=rank(sx),rank(sz)
            if 64-rx-rz!=12:continue
            cnt['k12']+=1
            c=lifted_product_code(g,A,B)
            x=distance_certificate(c.sx,c.sz,64,2);z=distance_certificate(c.sz,c.sx,64,2)
            lb=5 if x['witness'] is None and z['witness'] is None else min(q['upper'] or 5 for q in (x,z))
            if lb<5:cnt['witness_le4']+=1;continue
            cnt['d_ge5']+=1
            ds=[exact_distance_through(c.sx,c.sz,64,6),exact_distance_through(c.sz,c.sx,64,6)]
            low=min(q['lower'] for q in ds);row={'group':g,'A':A,'B':B,'basis_cnot':sum(x.bit_count() for x in c.sx+c.sz),'rank':[rx,rz],'distance':ds,'lower':low}
            if low>=7:
                row['distance']=[exact_distance_through(c.sx,c.sz,64,8),exact_distance_through(c.sz,c.sx,64,8)];row['lower']=min(x['lower'] for x in row['distance'])
                cnt['d_ge7']+=1
            finalists.append(row);print('candidate',row['group'],row['lower'],row['basis_cnot'],flush=True)
        print(g,dict(cnt),time.monotonic()-t0,flush=True)
    (Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r18-fault-geometry/lifted-product-search.json').write_text(json.dumps({'counts':dict(cnt),'unique':len(seen),'seconds':time.monotonic()-t0,'seed':180182,'finalists':finalists},indent=2)+'\n')
if __name__=='__main__':main()
