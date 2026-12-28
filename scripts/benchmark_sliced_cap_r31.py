"""Revisit precisely the seven fixed-cap refusals from the frozen panel."""
import gzip,json,time,argparse
from pathlib import Path
from benchmark_joint_observable_r22 import Case,family
from axiom_gtc.joint_observable_compiler import primitive_operator_cone
from axiom_gtc.certified_sliced_network import certified_sliced_expectation
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--hardware-only',action='store_true');a=p.parse_args()
    f=json.load(gzip.open(ROOT/'benchmarks/joint_observable_r22/validation.json.gz','rt'))['cases'];rows=json.loads(a.out.read_text())['cases'] if a.out.exists() else []
    completed={(r['case_index'],r['query']) for r in rows}
    for i,j in [(23,5)]+([] if a.hardware_only else [(22,k) for k in range(6)]):
        if (i,j) in completed:continue
        o=f[i];c=Case(family(o['family'],o['input_wires'],o['seed']),tuple(map(tuple,o['observables'])),o['seed'],line=o['line']);t=time.perf_counter()
        cone=primitive_operator_cone(c.n,c.primitive,[c.obs[j]])['program'];_,refs,_=c.references((j,));v=certified_sliced_expectation(c.n,cone,c.obs[j],coefficient_cap=512,max_flops=10_000_000)
        ref=float(refs[0]);contains=v['lower']-1e-12<=ref<=v['upper']+1e-12
        if not contains:raise ArithmeticError('independent reference outside interval')
        r={'case_index':i,'query':j,'reference':ref,'reference_contained':contains,'seconds':time.perf_counter()-t,'cone_rows':len(cone),**v};rows.append(r);a.out.write_text(json.dumps({'cases':rows},allow_nan=False)+'\n');print(i,j,r['admitted'],r.get('peak_coefficient_slots'),r.get('slices'),r.get('diameter'),r['seconds'],flush=True)
if __name__=='__main__':main()
