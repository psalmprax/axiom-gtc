"""Bounded global product-sharing discovery; independently check each new best.
A lower operation count is not automatic CPU admission.
"""
from pathlib import Path
import argparse,json,random,subprocess,tempfile,time,statistics
import numpy as np
from axiom_gtc.factored_phase_graph_r32 import (_components,_expr,_fact_expr,_pkey,lower,verify_graph,compile_factor_graph,c_function,c_vector_function,NativeFactoredPhase)
from axiom_gtc.continuum_phase_features import WideContinuumPhaseFeatures
from axiom_gtc.causal_fusion_r32 import R32ContinuumCausalModel
from benchmark_r4_hybrid_lifetime import data,blocks
ROOT=Path(__file__).resolve().parents[1]
def main():
    q=argparse.ArgumentParser();q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    p=WideContinuumPhaseFeatures().plan;original=compile_factor_graph(p);comps=[_components(p,x,z) for x,z in p.observables];best=(sum(o[0]!='c' for o in original['ops']),None,original['ops'],original['ends']);num=0
    for style in ('expanded','gain','frequency'):
        ex=tuple(_expr('m',[_fact_expr(_pkey(v),style) for v in group]) for group in comps)
        for policy in (0,1,2):
            for seed in range(1,33):
                ops,ends=lower(ex,32,seed=seed,policy=policy);num+=1;score=sum(o[0]!='c' for o in ops)
                if score<best[0]:verify_graph(p,ops,ends);best=(score,(style,policy,seed),ops,ends)
    # Generate a separate temporary artifact with the exact winning certificate.
    lib=ROOT/'native/continuum_phase/bin/linux-x86_64';rows=[];rng=np.random.default_rng(42);order=random.Random(243)
    with tempfile.TemporaryDirectory() as d:
        d=Path(d);src=d/'search.c';bin=d/'search.so'
        src.write_text('#include <math.h>\n#include <stddef.h>\ntypedef double axiom_v8 __attribute__((vector_size(64)));\nextern axiom_v8 _ZGVeN8v_sin(axiom_v8) __attribute__((target("avx512f")));\nextern axiom_v8 _ZGVeN8v_cos(axiom_v8) __attribute__((target("avx512f")));\n'+c_function('phase_search',p,best[2],best[3])+c_vector_function('phase_search_avx512','phase_search',p,best[2],best[3],8))
        subprocess.run(['cc','-O3','-shared','-fPIC','-fno-fast-math','-ffp-contract=off','-DAXIOM_LIBMVEC','-o',str(bin),str(src),'-lm','-lmvec'],check=True)
        import ctypes as C
        newlib=C.CDLL(str(bin));fn=newlib.phase_search_avx512;fn.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_void_p,C.c_void_p];fn.restype=C.c_int
        old=NativeFactoredPhase(p,lib/'libphase_factored_r32.so','phase_factor_64_avx512')
        def new(x,u):
            out=np.empty((len(x),23));dx=np.empty_like(x) if u is not None else None
            if fn(len(x),x.ctypes.data,u.ctypes.data if u is not None else None,out.ctypes.data,dx.ctypes.data if dx is not None else None):raise RuntimeError('search route')
            return out if u is None else (out,dx)
        vt=blocks(data()[0][1])[0]
        for folder in ('qtransformer-checkpoints','qtransformer-sparse-second'):
            path=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'/f'{folder}-wide-phase.npz'
            model=R32ContinuumCausalModel(path,'wide-phase',lib/'libphase_factored_r32.so')
            _,x=model.forward_with_angles(vt[:16]);x=np.ascontiguousarray(x,dtype=float);u=rng.normal(size=(len(x),23));r,g=old.evaluate(x,u);v,h=new(x,u);error=max(float(np.max(abs(r-v))),float(np.max(abs(g-h))));assert error<1e-10
            times={k:[] for k in ('old','new')}
            for _ in range(101):
                names=list(times);order.shuffle(names)
                for k in names:
                    t=time.perf_counter();(old.evaluate if k=='old' else new)(x,u);times[k].append(time.perf_counter()-t)
            med={k:statistics.median(v) for k,v in times.items()};rows.append({'folder':folder,'max_error':error,'median_seconds':med,'speedup':med['old']/med['new'],'times':times})
    # Not admitted into the shipped full-model route without separate full validation.
    a.out.write_text(json.dumps({'scope':'exploratory bounded sharing search; equal SIMD codegen kernel control, not full-model admission','trials':num,'incumbent_arithmetic':sum(v[0]!='c' for v in original['ops']),'candidate_arithmetic':best[0],'configuration':best[1],'ops':best[2],'ends':best[3],'rows':rows,'admitted':False},indent=2)+'\n')
    print(best[:2],[(r['folder'],r['speedup']) for r in rows],flush=True)
if __name__=='__main__':main()
