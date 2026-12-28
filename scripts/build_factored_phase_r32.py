"""Generate verified unrolled C for the two pinned R6 phase geometries."""
from pathlib import Path
import argparse,json,subprocess,hashlib
from axiom_gtc.continuum_phase_features import ContinuumPhaseFeatures,WideContinuumPhaseFeatures
from axiom_gtc.factored_phase_graph_r32 import compile_factor_graph,compile_searched_graph,baseline_graph,c_function,c_vector_function,graph_signature
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'native/continuum_phase/phase_factored_r32.c');p.add_argument('--binary',type=Path,default=ROOT/'native/continuum_phase/bin/linux-x86_64/libphase_factored_r32.so');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--portable',action='store_true');p.add_argument('--fusion-binary',type=Path,default=ROOT/'native/continuum_phase/bin/linux-x86_64/libcausal_fusion_r32.so');a=p.parse_args()
    out=['/* Generated from exact integer polynomial certificates. No fast-math. */','#include <math.h>','''#include <stddef.h>
#if defined(AXIOM_LIBMVEC)
typedef double axiom_v4 __attribute__((vector_size(32)));
typedef double axiom_v8 __attribute__((vector_size(64)));
extern axiom_v4 _ZGVdN4v_sin(axiom_v4) __attribute__((target("avx2")));
extern axiom_v4 _ZGVdN4v_cos(axiom_v4) __attribute__((target("avx2")));
extern axiom_v8 _ZGVeN8v_sin(axiom_v8) __attribute__((target("avx512f")));
extern axiom_v8 _ZGVeN8v_cos(axiom_v8) __attribute__((target("avx512f")));
#endif'''];rows=[]
    for e in [ContinuumPhaseFeatures(),WideContinuumPhaseFeatures()]:
        plan=e.plan;g=compile_factor_graph(plan);base,ends=baseline_graph(plan)
        variants=[('factor',g['ops'],g['ends']),('baseline',base,ends)]
        if plan.n==64:
            searched=compile_searched_graph(plan);variants.append(('search',searched['ops'],searched['ends']))
        for k,ops,rd in variants:
            name=f'phase_{k}_{plan.n}';out.append(c_function(name,plan,ops,rd))
            for lanes in (4,8):out.append(c_vector_function(name+('_avx2' if lanes==4 else '_avx512'),name,plan,ops,rd,lanes))
            rows.append({'name':name,'graph_sha256':graph_signature(plan,ops,rd),'ops':ops,'ends':rd,'multiplications':sum(v[0]=='m' for v in ops),'additions':sum(v[0]=='a' for v in ops),'total_arithmetic':sum(v[0]!='c' for v in ops),'geometry':plan.n,'factor_search':g if k=='factor' else None})
    a.source.parent.mkdir(parents=True,exist_ok=True);a.binary.parent.mkdir(parents=True,exist_ok=True);a.source.write_text('\n'.join(out))
    cmd=['cc','-O3','-fPIC','-shared','-fno-fast-math','-ffp-contract=off','-Wl,--build-id=none']+([] if a.portable else ['-DAXIOM_LIBMVEC'])+['-o',str(a.binary),str(a.source),'-lm']+([] if a.portable else ['-lmvec'])
    subprocess.run(cmd,check=True)
    fusion=ROOT/'native/continuum_phase/causal_fusion_r32.c'
    a.fusion_binary.parent.mkdir(parents=True,exist_ok=True)
    fusion_cmd=['cc','-O3','-fPIC','-shared','-fno-fast-math','-ffp-contract=off','-Wl,--build-id=none']+([] if a.portable else ['-DAXIOM_LIBMVEC'])+['-o',str(a.fusion_binary),str(fusion),'-lm']+([] if a.portable else ['-lmvec'])
    subprocess.run(fusion_cmd,check=True)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.source,a.binary,fusion,a.fusion_binary)}
    a.manifest.write_text(json.dumps({'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],'flags':['-O3','-fPIC','-shared','-fno-fast-math','-ffp-contract=off','-Wl,--build-id=none']+([] if a.portable else ['-DAXIOM_LIBMVEC','-lmvec']),'hashes':hashes,'rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
