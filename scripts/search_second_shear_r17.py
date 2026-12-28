"""Reproducibly verify the two-step polynomial shear and all minimal endpoints."""
from pathlib import Path
import json
from collections import Counter
from axiom_gtc.sparse_geometry_qec import *
from axiom_gtc.external_bicycle_qec import SHEAR_RECIPES

def minimum_coset(src,dst,l,m):
    rows=independent_rows(translates(src,l,m));v=dst;best=dst.bit_count();small=[];hist=Counter()
    for j in range(1<<len(rows)):
        if j:v^=rows[(j&-j).bit_length()-1]
        w=v.bit_count();hist[w]+=1
        if w<best:best=w;small=[]
        if w==best:small.append(v)
    return rows,best,small,dict(hist)

def cert(a,b):
    c=bicycle_code(4,8,a,b);ds={}
    for axis,ss,cc in [('X',c.sx,c.sz),('Z',c.sz,c.sx)]:
        d=exact_distance_through(ss,cc,64,6)
        if d['lower']>=7:d=exact_distance_through(ss,cc,64,8)
        if d['witness'] is not None:
            v=d['witness'];assert not any((v&w).bit_count()&1 for w in cc) and reduce_word(v,span_basis(ss))
        ds[axis]=d
    return {'a':a,'b':b,'k':c.k,'direct_basis_cnot':sum(v.bit_count() for v in c.sx+c.sz),'distances':ds,
            'lower':min(d['lower'] for d in ds.values())}

def main():
    old=R16_RECIPES['distance'];mid=SHEAR_RECIPES['shear10'];new=SHEAR_RECIPES['shear8'];l,m=4,8
    # B'=B+A*C, then A'=A+B'*D. The convolution identity is independently
    # checked by extracting coefficients relative to a basis of translates.
    def witness(src,diff):
        basis=independent_rows(translates(src,l,m));coef=span_coordinates(diff,basis)
        full=translates(src,l,m);poly=sum(1<<full.index(v) for i,v in enumerate(basis) if coef>>i&1)
        assert convolution(src,poly,l,m)==diff
        return poly
    C=witness(old['a'],old['b']^mid['b']);D=witness(mid['b'],mid['a']^new['a'])
    result={'shear_C':C,'shear_D':D,'selected_first':cert(mid['a'],mid['b']),'selected_second':cert(new['a'],new['b'])}
    rows,w,minimizers,hist=minimum_coset(mid['b'],mid['a'],l,m)
    result['second_coset']={'span_rank':len(rows),'count':1<<len(rows),'minimum_weight':w,'weight_histogram':hist,'minimizers':[]}
    for x in sorted(minimizers):
        c=cert(x,mid['b']);result['second_coset']['minimizers'].append(c);print(x,c['lower'],flush=True)
    result['terminal_cosets']={}
    for axis,src,dst in [('B',new['a'],new['b']),('A',new['b'],new['a'])]:
        rows,w,minimum,hist=minimum_coset(src,dst,l,m)
        result['terminal_cosets'][axis]={'span_rank':len(rows),'count':1<<len(rows),'minimum_weight':w,'minimizer_count':len(minimum),'weight_histogram':hist}
    root=Path(__file__).resolve().parents[1]
    (root/'docs/evidence/axiom-r17-external-qec/second-shear-search.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
