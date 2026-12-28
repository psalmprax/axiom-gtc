"""Fresh fixed-seed control: same readouts, independently replayed incumbent routes."""
import gzip,json,argparse,time
from pathlib import Path
from benchmark_joint_observable_r22 import Case,family,targets
from benchmark_open_readout_r31 import candidate
import benchmark_observable_rating_r30 as evaluator
from benchmark_observable_rating_r30 import signed_rows,evaluate
from qiskit import transpile as _transpile
# Arbitrary coherent input is not a clean-ancilla promise.
def _arbitrary_input_transpile(*args,**kwargs):return _transpile(*args,qubits_initially_zero=False,**kwargs)
evaluator.transpile=_arbitrary_input_transpile
import benchmark_joint_observable_r22 as source_translation
source_translation.transpile=_arbitrary_input_transpile
from benchmark_reconciled_full_r26 import native_circuit
from axiom_gtc.intrinsic_symplectic_r30 import intrinsic_affine_candidates
from axiom_gtc.joint_observable_compiler import plan_score,commuting_readout
from benchmark_segmented_affine_r23 import outcome
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[]
    # Distinct seeds fixed before execution; never select seeds on outcome.
    for j,f in enumerate(('QFT','QAOA','hardware_ansatz','Grover','random_clifford_t','mixed_radix_arithmetic')):
        q=family(f,6,313120+j);c=Case(q,targets(q.num_qubits,313120+j),313120+j)
        for k in (0,3):
            g=(k,);prior=[];new=[];refused=[]
            chart=commuting_readout(c.n,((c.obs[k],1),));direct=c.qc.copy()
            for op,*w in chart.gates:getattr(direct,op.lower())(*w)
            z=evaluate(c,g,"external_direct",direct,chart,trim=True)
            if "refused" in z:raise ArithmeticError(str(z))
            prior.append(z)
            for name in ('full','wire_cone','r21_slice','r22_joint'):
                s=signed_rows(c,g,name)
                if s is None:continue
                p,ch=s
                for route,pp in [(name,p),*[(name+'_'+r,v['program']) for r,v in intrinsic_affine_candidates(c.n,p).items()]]:
                    z=evaluate(c,g,route,native_circuit(c.n,pp,'star_high'),ch,trim=True)
                    if 'refused' not in z:prior.append(z)
                    else:refused.append(z)
            for mode,width in (('cx',8),('depth',12)):
                v=candidate(c,g,0,mode,width,2)
                if v is not None:
                    p,ch,_=v;z=evaluate(c,g,'r31_'+mode,native_circuit(c.n,p,'star_high'),ch,trim=True)
                    if 'refused' not in z:new.append(z)
                    else:refused.append(z)
            verdict={}
            for m in ('cx','depth'):
                old=min(prior,key=lambda v:plan_score(v,m));best=min(prior+new,key=lambda v:plan_score(v,m));verdict[m]={'control':old,'portfolio':best,'outcome':outcome(best,old,m)}
            rows.append({'family':f,'seed':313120+j,'query':k,'prior_routes':prior,'new_routes':new,'verdict':verdict,'refused':refused});a.out.write_text(json.dumps({'cases':rows},allow_nan=False));print(f,k,{m:v['outcome'] for m,v in verdict.items()},flush=True)
if __name__=='__main__':main()
