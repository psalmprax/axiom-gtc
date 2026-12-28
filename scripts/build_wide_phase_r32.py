"""Generate exact repeated-plaquette kernels to 4096 structured virtual wires."""
from pathlib import Path
import argparse,hashlib,json,subprocess,time
from axiom_gtc.wide_phase_geometry_r32 import make_wide_plan,verify_scaled_identity
from axiom_gtc.continuum_phase_features import WideContinuumPhaseFeatures
from axiom_gtc.factored_phase_graph_r32 import polys_from_plan,compile_factor_graph,c_function,c_vector_function,graph_signature
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--portable',action='store_true');p.add_argument('--source',type=Path,default=ROOT/'native/continuum_phase/phase_wide_r32.c');p.add_argument('--binary',type=Path,default=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_wide_r32.so');a=p.parse_args()
    base,_=make_wide_plan(64);assert base.polynomials==polys_from_plan(WideContinuumPhaseFeatures().plan)
    out=['/* Generated; exact bounded structured repeated-plaquette family. */','#include <math.h>','#include <stddef.h>','''#if defined(AXIOM_LIBMVEC)
typedef double axiom_v4 __attribute__((vector_size(32)));
typedef double axiom_v8 __attribute__((vector_size(64)));
extern axiom_v4 _ZGVdN4v_sin(axiom_v4) __attribute__((target("avx2")));
extern axiom_v4 _ZGVdN4v_cos(axiom_v4) __attribute__((target("avx2")));
extern axiom_v8 _ZGVeN8v_sin(axiom_v8) __attribute__((target("avx512f")));
extern axiom_v8 _ZGVeN8v_cos(axiom_v8) __attribute__((target("avx512f")));
#endif'''];rows=[]
    for n in (64,128,256,512,1024,2048,4096):
        t=time.perf_counter();plan,nullity=make_wide_plan(n);verify_scaled_identity(base,plan);g=compile_factor_graph(plan,include_baseline=False);setup=time.perf_counter()-t
        name=f'phase_wide_{n}';out.append(c_function(name,plan,g['ops'],g['ends']))
        for lanes in (4,8):out.append(c_vector_function(name+('_avx2' if lanes==4 else '_avx512'),name,plan,g['ops'],g['ends'],lanes))
        rows.append(dict(width=n,active_generators=len(plan.masks),independent_angles=16,readouts=23,max_character_nullity=max(nullity),local_features_exact=22,global_power=n//64,arithmetic=sum(v[0]!='c' for v in g['ops']),multiplications=sum(v[0]=='m' for v in g['ops']),additions=sum(v[0]=='a' for v in g['ops']),graph_nodes=len(g['ops']),trig_inputs=32,compiled_constant_count=sum(v[0]=='c' for v in g['ops']),setup_seconds=setup,graph_sha256=graph_signature(plan,g['ops'],g['ends']),ops=g['ops'],ends=g['ends']))
        print(n,rows[-1]['arithmetic'],setup,flush=True)
    a.source.write_text('\n'.join(out));cmd=['cc','-O3','-fPIC','-shared','-fno-fast-math','-ffp-contract=off','-Wl,--build-id=none']+([] if a.portable else ['-DAXIOM_LIBMVEC'])+['-o',str(a.binary),str(a.source),'-lm']+([] if a.portable else ['-lmvec']);subprocess.run(cmd,check=True)
    a.manifest.write_text(json.dumps({'scope':'exact global GF(2) reference verified against local component products and 64-wire feature power identity; no statevector allocation; structured family only','hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.source,a.binary)},'rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
