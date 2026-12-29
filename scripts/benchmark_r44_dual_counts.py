import json
from collections import Counter
from axiom_gtc.r44_dual_reciprocal import *
from axiom_gtc.r44_rolling_tensor import selected_template
from axiom_gtc.r41_series_gates import scaled_counts,inverse_compute,product_template
from axiom_gtc.r42_clean_inverse import clean_inverse_gates
I=Counter(o for o,q in clean_inverse_gates(12));old=Counter(o for o,*q in inverse_compute(12)[1]);delta={o:I[o]-old[o] for o in set(I)|set(old)}
pdelta=sum(o=='CX' for o,*_ in selected_template(12))-sum(o=='CX' for o,*_ in product_template(12))
def baseline(n):
 r=scaled_counts(n,12,0);c=Counter(r['gates']);c.update({o:2*v for o,v in delta.items()});c['CCX']+=24;c['CX']+=pdelta*r['field_products'];return c
B=Counter();N=Counter();P=Counter();chosen=[];rows=[]
for n in range(2,71):
 b=baseline(n);c=Counter(rolled_counts(n,12));B.update(b);N.update(c)
 if c['CCX']<b['CCX'] and sum(c.values())<=sum(b.values()):P.update(c);chosen.append(n)
 else:P.update(b)
 rows.append(dict(length=n,baseline=dict(b),dual=dict(c)))
r=dict(scope='one forward transcript arithmetic pass; prospective exact rolling chart counts, no full dual reciprocal stream; Pareto gate requires lower CCX and no total primitive increase',baseline=dict(B),dual=dict(N),admitted_lengths=chosen,portfolio=dict(P),rows=rows)
open('benchmarks/r44/dual_counts.json','w').write(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items() if k!='rows'})
