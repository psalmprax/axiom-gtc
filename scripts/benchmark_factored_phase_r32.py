"""Actual trained model A/B, historical DAG vs equal-codegen control vs R32."""
from pathlib import Path
import argparse,hashlib,json,random,time,statistics
import numpy as np
from axiom_gtc.continuum_phase_features import ContinuumPhaseFeatures,WideContinuumPhaseFeatures
from axiom_gtc.continuum_phase_dag import PhaseProductDAG
from axiom_gtc.factored_phase_graph_r32 import NativeFactoredPhase
from axiom_gtc.frozen_hybrid_inference import FrozenCausalModel
from axiom_gtc.causal_fusion_r32 import R32ContinuumCausalModel
from axiom_gtc.continuum_causal_head import frozen_trunk,final_logits
from benchmark_r4_hybrid_lifetime import data,blocks,metrics
from benchmark_r31_continuum_transfer import hand_expectation
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def err(a,b):return float(np.max(np.abs(a-b)))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    lib=ROOT/'native/continuum_phase/bin/linux-x86_64';source=ROOT/'docs/evidence/axiom-ir-r6-continuum-wide'
    parts,_=data();vt,_,_=blocks(parts[1]);tx,ty,tm=blocks(parts[2]);rng=np.random.default_rng(81575);order=random.Random(2741)
    records=[]
    for mode,ctor in [('phase',ContinuumPhaseFeatures),('wide-phase',WideContinuumPhaseFeatures)]:
        engine=ctor(library=lib/'libphase_polynomial.so');p=engine.plan;n=p.n
        routes={'R6-DAG':PhaseProductDAG(p,lib/'libphase_polynomial.so'),'unrolled-R6':NativeFactoredPhase(p,lib/'libphase_factored_r32.so',f'phase_baseline_{n}',baseline=True),'R32-factor':NativeFactoredPhase(p,lib/'libphase_factored_r32.so',f'phase_factor_{n}')}
        for typ in ('baseline','factor'):
            for isa in ('avx2','avx512'):
                routes[f'{typ}-{isa}']=NativeFactoredPhase(p,lib/'libphase_factored_r32.so',f'phase_{typ}_{n}_{isa}',baseline=typ=='baseline')
        for folder in ('qtransformer-checkpoints','qtransformer-sparse-second'):
            path=source/f'{folder}-{mode}.npz';m=FrozenCausalModel.__new__(FrozenCausalModel);m.w=dict(np.load(path,allow_pickle=False));theta=m.w['block2.ffn.circuit.theta']
            def forwards(plan,tok):
                x,z=frozen_trunk(m,tok);h=np.tanh(m.lin(z,'block2.ffn.input')).reshape(-1,8)
                aa=engine.angles(h,theta);f=plan.evaluate(aa);v=m.lin(f,'block2.ffn.output').reshape(x.shape)
                return final_logits(m,x+v),aa
            _,aa=forwards(routes['R6-DAG'],vt[:16]);u=rng.normal(size=(len(aa),23));reference,g=routes['R6-DAG'].evaluate(aa,u);trie,tg=p.evaluate(aa,u)
            dense=hand_expectation(aa,p.masks,p.angle_ids,p.observables,n,u) if n==8 else None
            checks={}
            for name,route in routes.items():
                v,d=route.evaluate(aa,u);e=err(v,reference);ge=err(d,g);assert max(e,ge,err(v,trie),err(d,tg))<1e-10
                de=max(err(v,dense[0]),err(d,dense[1])) if dense else None
                if de is not None:assert de<1e-10
                # Directional derivative of the shared parameter vector; tests aggregate offsets.
                direction=rng.normal(size=16);step=1e-5
                fd=np.sum((route.evaluate(aa+step*direction)-route.evaluate(aa-step*direction))*u,axis=1)/(2*step)
                fderr=err(fd,d@direction);assert fderr<1e-6
                checks[name]=dict(feature_max_error=e,vjp_max_error=ge,dense_max_error=de,fd_error=fderr)
            # Stress trig zeros, tiny/negative/large angles, repeated offset.
            control=np.array([[0.]*16,[np.pi/2]*16,[np.pi]*16,[1.e-12]*16,[1e3]*16]+[list(v) for v in rng.uniform(-20,20,(64,16))]);up=rng.normal(size=(len(control),23));v,d=routes['R6-DAG'].evaluate(control,up)
            for name,route in routes.items():
                w,h=route.evaluate(control,up);checks[name]['stress_error']=max(err(v,w),err(d,h));assert checks[name]['stress_error']<1e-10
            # Interleaved same batch, timed forward-only and forward+VJP.
            kt={k:[] for k in routes};ft={k:[] for k in routes}
            for _ in range(61):
                keys=list(routes);order.shuffle(keys)
                for k in keys:
                    t=time.perf_counter();routes[k].evaluate(aa,u);kt[k].append(time.perf_counter()-t)
                    t=time.perf_counter();routes[k].evaluate(aa);ft[k].append(time.perf_counter()-t)
            # Identically generated SIMD baseline controls isolate graph
            # improvements; fused attention controls isolate the trunk gain.
            configs={'R6-DAG':('legacy','none'),'unrolled-R6':('baseline','none'),'R32-factor':('factor','none')}
            configs.update({f'{kind}-{isa}':(f'{kind}_{isa}','none') for kind in ('baseline','factor') for isa in ('avx2','avx512')})
            configs.update({f'{kind}-fused-{fusion}':(f'{kind}_avx512',fusion) for kind in ('baseline','factor') for fusion in ('scalar','vector')})
            models={}
            for name,(route,fusion) in configs.items():
                models[name]=R32ContinuumCausalModel(path,mode,lib/'libphase_factored_r32.so',route=route,fusion_library=lib/'libcausal_fusion_r32.so',fusion=fusion,legacy_library=lib/'libphase_polynomial.so')
            def full(toks,repeats):
                times={k:[] for k in models};logits={}
                for _ in range(repeats):
                    keys=list(models);order.shuffle(keys)
                    for k in keys:
                        t=time.perf_counter();v=np.concatenate([models[k](toks[i:i+32]) for i in range(0,len(toks),32)]);times[k].append(time.perf_counter()-t);logits[k]=v
                return times,logits
            validation,vl=full(vt,5);vm={k:statistics.median(v) for k,v in validation.items()}
            selection=min(models,key=lambda k:vm[k]);chosen=selection if vm['R6-DAG']>=1.03*vm[selection] else 'R6-DAG'
            test,logits=full(tx,5);mm={k:statistics.median(v) for k,v in test.items()};km={k:statistics.median(v) for k,v in kt.items()};fm={k:statistics.median(v) for k,v in ft.items()}
            for name in models:
                le=err(logits['R6-DAG'],logits[name]);arg=int(np.count_nonzero(logits['R6-DAG'].argmax(-1)[tm]!=logits[name].argmax(-1)[tm]));assert le<1e-9 and arg==0
                checks.setdefault(name,{}).update(logit_error=le,argmax_differences=arg,validation_logit_error=err(vl['R6-DAG'],vl[name]))
            row=dict(mode=mode,folder=folder,weights_sha256=sha(path),targets=int(tm.sum()),checks=checks,heldout=metrics(logits['R6-DAG'],ty,tm),graph_search=routes['R32-factor'].graph['candidates'],selected_graph=routes['R32-factor'].graph['selected'],component_counts=routes['R32-factor'].graph['component_counts'],
                kernel_vjp_medians=km,kernel_forward_medians=fm,validation_medians=vm,test_medians=mm,validation_selected=chosen,raw={'kernel_vjp':kt,'kernel_forward':ft,'validation':validation,'test':test},factor_speedup={'scalar_vjp':km['R6-DAG']/km['R32-factor'],'scalar_forward':fm['R6-DAG']/fm['R32-factor'],'simd_vjp':km['R6-DAG']/km['factor-avx512'],'simd_forward':fm['R6-DAG']/fm['factor-avx512'],'simd_vs_unrolled_vjp':km['baseline-avx512']/km['factor-avx512'],'simd_vs_unrolled_forward':fm['baseline-avx512']/fm['factor-avx512'],'selected_full_model':mm['R6-DAG']/mm[chosen],'factor_fused_vs_R6':mm['R6-DAG']/mm['factor-fused-vector'],'factor_fused_vs_equal_codegen':mm['baseline-fused-vector']/mm['factor-fused-vector']})
            records.append(row);a.out.write_text(json.dumps({'scope':'four pinned actual trained checkpoints, same NumPy full-model inference and FP64 angles. Native unrolled control isolates code generation. 5 paired validation and heldout passes; 61 paired kernel and VJP calls. Optional vector routes use runtime ISA fallbacks; fused causal attention preserves the FP32 first QK product and double-precision remainder. No retraining or hardware claims.','rows':records},indent=2,allow_nan=False)+'\n')
            print(n,folder,chosen,row['factor_speedup'],flush=True)
if __name__=='__main__':main()
