"""Finite sparse CSS search at fixed 64 physical/12 logical capacity."""
from pathlib import Path
from random import Random
from collections import Counter
import json,sys,time
from axiom_gtc.sparse_geometry_qec import *
from axiom_gtc.rank_exchange_css64 import rank_exchange_css64
from axiom_gtc.streamed_information_qec import exact_one_bounds
from benchmark_information_css_schedule_r10 import TRAIN,HOLD

def main(root):
    root=Path(root);rng=Random(2026122816);records=[];summary=[];seen=set()
    dims=[(1,32),(2,16),(4,8),(2,15),(3,10),(5,6),(1,30),(1,31),(1,28),(3,9),(1,29)]
    for l,m in dims:
        n=l*m;counts=Counter()
        for i in range(2200):
            counts['draws']+=1
            if i%3==0:
                a=sum(1<<j for j in rng.sample(range(n),rng.choice((2,3,4,5,6))))
                b=sum(1<<j for j in rng.sample(range(n),rng.choice((2,3,4,5,6))))
            else:
                f=sum(1<<j for j in rng.sample(range(n),rng.choice((2,3,4))))
                a=convolution(f,sum(1<<j for j in rng.sample(range(n),rng.choice((1,2,3,4)))),l,m)
                b=convolution(f,sum(1<<j for j in rng.sample(range(n),rng.choice((1,2,3,4)))),l,m)
            if not a or not b or a.bit_count()+b.bit_count()>12:continue
            sx,sz=bicycle_rows(l,m,a,b)
            if len(sx)+len(sz)!=52:continue
            counts['rank_admitted']+=1
            # Canonical row-space identity independent of generating rows.
            # Store a reduced span after clearing lower pivot bits.
            def canonical(rows):
                b=span_basis(rows)
                for p in sorted(b):
                    for q in sorted(b):
                        if q>p and b[q]>>p&1:b[q]^=b[p]
                return tuple(sorted(b.values()))
            key=canonical(sx),canonical(sz)
            if key in seen:continue
            seen.add(key);counts['distinct_rank_admitted']+=1
            dx=distance_certificate(sx,sz,64,2);dz=distance_certificate(sz,sx,64,2)
            d=min(dx['upper'] or 5,dz['upper'] or 5)
            if d<5:counts['distance_le4']+=1;continue
            counts['distance_ge5']+=1
            gates=sum(x.bit_count() for x in sx+sz)
            records.append({'group':[l,m],'a':a,'b':b,'active':2*n,'gates':gates,'rank':[len(sx),len(sz)],'distance_ge5':True})
        summary.append({'group':[l,m],**counts});print(l,m,counts,flush=True)
    # Pareto screen: retain cheapest candidates in each geometry and
    # cheapest full-64 and padded designs. Full distance audit to weight 6.
    selected=[]
    for l,m in dims:
        candidates=sorted((r for r in records if r['group']==[l,m]),key=lambda r:(r['gates'],r['a'],r['b']))
        selected.extend(candidates[:6])
    finals=[]
    for i,r in enumerate(selected):
        c=bicycle_code(*r['group'],r['a'],r['b'])
        dx=exact_distance_through(c.sx,c.sz,64,6);dz=exact_distance_through(c.sz,c.sx,64,6)
        sx=low_weight_basis(c.sx);sz=low_weight_basis(c.sz);opt=css_from_rows(64,sx,sz)
        assert any((x&z).bit_count()&1 for x,z in zip(opt.lx,opt.lz))
        r={**r,'id':i,'dx':dx,'dz':dz,'distance_lower':min(dx['lower'],dz['lower']),
           'optimized_gates':sum(v.bit_count() for v in sx+sz),'sx':sx,'sz':sz,'lx':opt.lx,'lz':opt.lz}
        finals.append(r);print('distance',i,r['group'],r['gates'],r['optimized_gates'],dx['lower'],dx['upper'],dz['lower'],dz['upper'],flush=True)
    # Circuit co-design finalists: best distance and lowest check burden
    # within each full/padded regime, plus globally efficient Pareto options.
    indexes=set()
    for active64 in (True,False):
        pool=[r for r in finals if (r['active']==64)==active64]
        if not pool:continue
        indexes.add(min(pool,key=lambda r:(-r['distance_lower'],r['optimized_gates']))['id'])
        indexes.update(r['id'] for r in sorted(pool,key=lambda r:(r['optimized_gates'],-r['distance_lower']))[:3])
    # Include any distance >=7 candidate; cap actual evaluation to 12.
    indexes.update(r['id'] for r in sorted(finals,key=lambda r:(-r['distance_lower'],r['optimized_gates']))[:4])
    baseline=rank_exchange_css64();bm,be=build_sparse_model(baseline)
    ref=exact_one_bounds(bm.base,be,bm.probes,bm.actions,bm.decoder.one_table,TRAIN,[1e-4]*4)
    for i in sorted(indexes)[:12]:
        r=finals[i];c=MultiCSSCode(64,tuple(r['sx']),tuple(r['sz']),tuple(r['lx']),tuple(r['lz']))
        variants=[]
        for axes,seeds in [('ZX',(7,16)),('XZ',(7,16)),('ZX',(3,9))]:
            m,ev=build_sparse_model(c,axes=axes,seeds=seeds)
            t=exact_one_bounds(m.base,ev,m.probes,m.actions,m.decoder.one_table,TRAIN,[1e-4]*4)
            score=max(v['upper']/q['upper'] for v,q in zip(t,ref))
            variants.append({'axes':axes,'seeds':seeds,'ticks':len(m.base.ticks),'cnot':m.base.counts['cnot'],'score':score,'train':t})
        r['circuit_variants']=variants;r['selected_variant']=min(range(len(variants)),key=lambda i:(variants[i]['score'],variants[i]['ticks']))
        print('circuit',i,r['distance_lower'],r['optimized_gates'],variants[r['selected_variant']]['score'],flush=True)
    evaluated=[r for r in finals if 'selected_variant'in r]
    if not evaluated:raise AssertionError("no sparse finalist")
    # Freeze three orthogonal goals before comparing actual noisy holdouts.
    best=min(evaluated,key=lambda r:(r['circuit_variants'][r['selected_variant']]['score'],-r['distance_lower'],r['optimized_gates']))
    full=min((r for r in evaluated if r['active']==64),key=lambda r:(r['circuit_variants'][r['selected_variant']]['score'],-r['distance_lower']),default=best)
    high=min(evaluated,key=lambda r:(-r['distance_lower'],r['circuit_variants'][r['selected_variant']]['score']))
    out={'schema':'axiom.r16.sparse-geometry-search/v1','seed':2026122816,'summary':summary,'rank_and_distance_admitted':records,
         'finalists':finals,'baseline_train':ref,'selected':{'risk':best['id'],'full64':full['id'],'distance':high['id']},
         'semantics':'Only training noise profiles used for circuit ranking; distance certificates exhaustive within stated half-weight cap.'}
    root.joinpath('search.json').write_text(json.dumps(out,indent=2)+'\n');print('selected',out['selected'],flush=True)
if __name__=='__main__':main(sys.argv[1])
