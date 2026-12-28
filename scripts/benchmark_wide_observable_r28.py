"""Bounded wide 64-wire readout extension on the six formerly tied spin cases."""
import argparse,gzip,json,time
from pathlib import Path
from axiom_gtc.commutation_frontier import frontier_candidates
from axiom_gtc.reconciled_full_unitary import _proxy
from axiom_gtc.joint_observable_compiler import commuting_readout,plan_score
from benchmark_native_observable_r26 import route_rows
from benchmark_joint_observable_r22 import Case,family,targets,gate_program,primitive
from benchmark_rolling_frame_r25 import verify
from benchmark_reconciled_full_r26 import native_circuit
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args();base=json.load(gzip.open(ROOT/'benchmarks/joint_observable_r22/validation.json.gz','rt'))['cases'][21];prior=json.load(gzip.open(ROOT/'benchmarks/reconciled_frame_r26/validation.json.gz','rt'))['observable'][21];q=family(base['family'],base['input_wires'],base['seed']);case=Case(q,targets(q.num_qubits,base['seed']),base['seed'],line=base['line']);rows=[]
    for i,old in enumerate(prior['single']):
        start=time.perf_counter();group=(i,);route=old['depth']['chosen']['route'];body,rd,plan=route_rows(case,group,route);chart=commuting_readout(case.n,rd)
        prog=tuple(body)+tuple(chart.gates);expanded=primitive(gate_program(case.n,prog));candidates=frontier_candidates(case.n,expanded,window=96);ranked=sorted(candidates,key=lambda k:_proxy(candidates[k]['program'],'depth'))[:2];receipts=[];refused=[]
        for k in ranked:
            try:r=verify(case,group,'r28_wide_'+k,native_circuit(case.n,candidates[k]['program'],'star_high'),chart,plan);receipts.append(r)
            except AssertionError as e:refused.append({'route':k,'error':str(e)})
        row={'index':i,'old_depth':old['depth']['chosen']['max_depth'],'old_cx':old['cx']['chosen']['cx'],'new_receipts':receipts,'refused':refused};rows.append(row);a.out.write_text(json.dumps({'scope':'wide frozen spin case, independent MPS readout','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(i,row['old_depth'],[(r['cx'],r['max_depth']) for r in receipts],refused,round(time.perf_counter()-start,2),flush=True)
