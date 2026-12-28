"""Exact coset shear search around the frozen distance-8 translation code."""
from axiom_gtc.sparse_geometry_qec import *
from pathlib import Path
import json,time,collections
def main():
    r=R16_RECIPES['distance'];l,m=r['group'];a,b=r['a'],r['b'];out=[]
    for src,dst,axis in [(a,b,'B'),(b,a,'A')]:
        rows=independent_rows(translates(src,l,m));v=dst;best=dst.bit_count();small=[];hist=collections.Counter()
        for j in range(1<<len(rows)):
            if j:v^=rows[(j&-j).bit_length()-1]
            w=v.bit_count();hist[w]+=1
            if w<best:best=w;small=[]
            if w==best:small.append(v)
        infos=[]
        for v in sorted(small):
            aa,bb=(a,v) if axis=='B' else (v,b)
            c=bicycle_code(l,m,aa,bb)
            ds={}
            for name,ss,cc in [('X',c.sx,c.sz),('Z',c.sz,c.sx)]:
                d=exact_distance_through(ss,cc,c.n,6);ds[name]=d
            low=min(x['lower'] for x in ds.values())
            if low>=7:
                for name,ss,cc in [('X',c.sx,c.sz),('Z',c.sz,c.sx)]:
                    ds[name]=exact_distance_through(ss,cc,c.n,8)
            row={'a':aa,'b':bb,'weight':aa.bit_count()+bb.bit_count(),'distance':ds,'lower':min(x['lower'] for x in ds.values()),'k':c.k}
            infos.append(row);print(axis,aa,bb,row['lower'],flush=True)
        out.append({'axis':axis,'span_rank':len(rows),'count':1<<len(rows),'minimum_weight':best,'weight_histogram':dict(hist),'minimizers':infos})
    root=Path(__file__).resolve().parents[1]
    (root/'docs/evidence/axiom-r17-external-qec/translation-shear-search.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
