"""Exact parity-join search over simultaneous eight-direction schedules."""
import json,random,time
from pathlib import Path
from itertools import permutations,combinations
from collections import defaultdict,Counter
from axiom_gtc.sparse_geometry_qec import support,group_tables
from axiom_gtc.external_bicycle_qec import SHEAR_RECIPES,R18_SHEAR_ALTERNATIVES,translation_parallel_extraction
from axiom_gtc.correlated_detector_qec import detector_view,categorical_columns
from axiom_gtc.information_css_schedule import event_signatures
from benchmark_external_qec_bposd_r17 import profile
from search_fault_circuit_r18 import order2_risk

def join_orders(a,b,l,m):
    add,neg=group_tables(l,m);a=tuple(support(a));b=tuple(support(b))
    if len(a)!=4 or len(b)!=4:raise ValueError("four directions per half")
    p=list(permutations(range(4)));n=8;patterns=[]
    for aa in combinations(range(n),4):
        bb=tuple(i for i in range(n) if i not in aa);left=defaultdict(list);right=defaultdict(list)
        for xa in p:
            ta={i:aa[j] for j,i in enumerate(xa)}
            for zb in p:
                tb={i:bb[j] for j,i in enumerate(zb)};s=0
                for i in range(4):
                    for j in range(4):
                        if ta[i]<tb[j]:s^=1<<add[a[i]][b[j]]
                left[s].append((xa,zb))
        for xb in p:
            tb={i:bb[j] for j,i in enumerate(xb)}
            for za in p:
                ta={i:aa[j] for j,i in enumerate(za)};s=0
                for i in range(4):
                    for j in range(4):
                        if tb[j]<ta[i]:s^=1<<add[a[i]][b[j]]
                right[s].append((xb,za))
        valid=[]
        for k in left.keys() & right.keys():
            # A parity join is exact for every X/Z ancilla pair on G.
            for xa,zb in left[k]:
                for xb,za in right[k]:
                    valid.append((xa,xb,za,zb))
        if valid:patterns.append((aa,bb,valid))
    def order(aa,bb,entry):
        xa,xb,za,zb=entry;X=[None]*8;Z=[None]*8
        for q,i,j in zip(aa,xa,za):X[q]=(0,a[i]);Z[q]=(1,neg[a[j]])
        for q,i,j in zip(bb,xb,zb):X[q]=(1,b[i]);Z[q]=(0,neg[b[j]])
        return X,Z
    return patterns,order

def main():
    root=Path(__file__).resolve().parents[1]/'docs/evidence/axiom-r18-fault-geometry';rng=random.Random(180053);out=[]
    for recipe,width in [('shear8',64),('shearalt5',64),('shearalt3',52)]:
        r=SHEAR_RECIPES.get(recipe,R18_SHEAR_ALTERNATIVES.get(recipe));gg,fn=join_orders(r['a'],r['b'],*r['group'])
        count=sum(len(x[2]) for x in gg);print(recipe,'valid patterns',len(gg),'orders',count,flush=True)
        sampled=[]
        for aa,bb,v in gg:
            # independent bounded sample per crossing pattern, with exact
            # physical pullback before any risk ranking.
            for e in rng.sample(v,min(6,len(v))):
                order=fn(aa,bb,e);s,r0,cert=translation_parallel_extraction(recipe,ancillas=width,redundant=width==64,seed=0,direction_order=order)
                es=event_signatures(s)
                scores=[]
                for axis in ('X','Z'):
                    v0=detector_view(s,r0,axis,1,False);_,cc=categorical_columns(s,v0,profile(.005),es);scores.append(order2_risk(cc)['risk'])
                sampled.append({'order':order,'pattern':aa,'score':sum(scores)/2})
        sampled.sort(key=lambda x:x['score'])
        out.append({'recipe':recipe,'width':width,'valid_pattern_count':len(gg),'valid_orders':count,'samples':sampled})
        print(recipe,'scored',len(sampled),'best',sampled[0]['score'],flush=True)
    (root/'crossing-order-search.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
if __name__=='__main__':main()
