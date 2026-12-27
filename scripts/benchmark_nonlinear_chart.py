"""Fresh hidden nonlinear phase chart with exact analytic control."""
from pathlib import Path
import json
from random import Random
from time import perf_counter
import subprocess
import sys
import resource
from axiom_gtc.exact_frame_simulator import Cyclo,CZERO
from axiom_gtc.exact_factored_batch_readout import FactoredBatchFrameSimulator
from axiom_gtc.exact_multiaxis_chart import MultiaxisChartSimulator
from axiom_gtc.exact_nonlinear_chart import NonlinearChartSimulator
ROOT=Path(__file__).resolve().parents[1]
def fixture(n):
    seed=322119+n;r=Random(seed)
    prefix=[['CX',*r.sample(range(n),2)] for _ in range(n*8)]
    suffix=[['CX',*r.sample(range(n),2)] for _ in range(n*8)]
    gates=[['H',q] for q in range(n)]+prefix+[['CCZ',i,i+1,i+2] for i in range(0,n,3)]+suffix
    def image(x):
        for _,c,t in suffix:
            if x>>c&1:x^=1<<t
        return x
    # Independent groups of CCZ|+++>, <X_i>=1/2; choose two distinct
    # triplets and conjugate the X operators through the suffix.
    probes=[(image(1),0),(image(1<<3),0),(image(1|(1<<3)),0),(0,1)]
    return dict(n=n,seed=seed,gates=gates,indices=[0,(1<<n)-1]+[r.getrandbits(n) for _ in range(6)],probes=probes)

def run(f,backend):
    cls={'r4':FactoredBatchFrameSimulator,'r5-core':MultiaxisChartSimulator,'r5-nonlinear':NonlinearChartSimulator}[backend]
    t=perf_counter();s=cls(f['n'],max_support=64,max_total_support=4096)
    try:
        s.run(f['gates']);built=perf_counter()
        values=s.basis_probabilities(f['indices']);pauli=[s.pauli_expectation(x,z) for x,z in f['probes']];done=perf_counter()
        assert values==[Cyclo((1,0,0,0),f['n'])]*len(values)
        assert pauli==[Cyclo((1,0,0,0),1),Cyclo((1,0,0,0),1),Cyclo((1,0,0,0),2),CZERO]
        return dict(status='exact',build_s=built-t,query_s=done-built,total_s=done-t,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    probabilities=[p.json() for p in values],paulis=[p.json() for p in pauli],
                    metrics=s.metrics(),localization=s.localization_metrics() if backend!='r4' else None)
    except ValueError as exc:
        return dict(status='resource-refusal',reason=str(exc),elapsed_s=perf_counter()-t,metrics=s.metrics())

def main():
    if len(sys.argv)>1:print(json.dumps(run(json.loads(sys.stdin.read()),sys.argv[1])));return
    rows=[]
    for n in (6,12,24,48,96):
        f=fixture(n);row={'fixture':f}
        for backend in ('r4','r5-core','r5-nonlinear'):
            try:
                p=subprocess.run([sys.executable,__file__,backend],input=json.dumps(f),capture_output=True,text=True,timeout=12,check=True)
                row[backend]=json.loads(p.stdout)
            except subprocess.TimeoutExpired:row[backend]={'status':'whole-process-timeout','cap_s':12}
        if row['r4']['status']==row['r5-nonlinear']['status']=='exact':row['speedup']=row['r4']['total_s']/row['r5-nonlinear']['total_s']
        rows.append(row);print(n,*(row[b]['status'] for b in ('r4','r5-core','r5-nonlinear')),row.get('speedup'),flush=True)
    (ROOT/'docs/evidence/virtual-frame-r3/nonlinear-benchmark.json').write_text(json.dumps({'scope':'one matched process each; exact analytic probability and phase-sensitive Pauli controls; same factor caps','rows':rows},separators=(',',':'))+'\n')
if __name__=='__main__':main()
