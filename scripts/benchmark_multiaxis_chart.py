"""Fresh deterministic structural challenges to R4 factor-chart execution.

A subprocess deadline includes build + query + sampling + serialization,
not an isolated operation timeout. Resource refusals are not speed ratios.
"""
from pathlib import Path
import json
from random import Random
from time import perf_counter
import subprocess
import sys
import resource
from axiom_gtc.exact_frame_simulator import Cyclo,CONE,CZERO
from axiom_gtc.exact_factored_batch_readout import FactoredBatchFrameSimulator
from axiom_gtc.exact_dormant_chart import DormantChartSimulator
from axiom_gtc.exact_multiaxis_chart import MultiaxisChartSimulator

ROOT=Path(__file__).resolve().parents[1]
def fixture(family,n,seed):
    r=Random(seed);network=[['CX',*r.sample(range(n),2)] for _ in range(n*8)]
    if family=='hidden-rotation':
        gates=[['H',q] for q in range(n)]+[['S',q] for q in range(0,n,3)]+network+[['T' if q%2 else 'TDG',q] for q in range(n)]
    else:
        gates=[v for q in range(n) for v in [['H',q],['T',q],['H',q]]]+network
    indices=[0,(1<<n)-1]+[r.getrandbits(n) for _ in range(6)]
    return dict(n=n,seed=seed,family=family,gates=gates,network=network,indices=indices,shots=32)


def analytic(fixture):
    n=fixture['n'];family=fixture['family']
    # Each CX is self-inverse, so a coordinate permutation is inverted in
    # reverse gate order. Local H T H probabilities are exact cyclotomic.
    p0=Cyclo((2,1,0,-1),2);p1=Cyclo((2,-1,0,1),2)
    def prob(y):
        if family=='hidden-rotation':return Cyclo((1,0,0,0),n)
        for _,c,t in reversed(fixture['network']):
            if y>>c&1:y^=1<<t
        p=CONE
        for q in range(n):p=p*(p1 if y>>q&1 else p0)
        return p
    return [prob(i).json() for i in fixture['indices']]


def run(fixture,backend):
    cls={'r4':FactoredBatchFrameSimulator,'dormant':DormantChartSimulator,'multiaxis':MultiaxisChartSimulator}[backend]
    t=perf_counter();s=cls(fixture['n'],max_support=1024,max_total_support=4096)
    try:
        s.run(fixture['gates']);built=perf_counter()
        values=[p.json() for p in s.basis_probabilities(fixture['indices'])];queried=perf_counter()
        assert values==analytic(fixture),'exact analytic disagreement'
        # Only localized sampler is invoked on readout challenges; old
        # exact routes run same shots and can explicitly refuse.
        if fixture['family']=='hidden-readout':
            draws=s.sample_z(fixture['shots'],seed=fixture['seed']);done=perf_counter()
            assert len(draws)==fixture['shots']
        else:draws=[];done=queried
        return dict(status='exact',build_s=built-t,query_s=queried-built,sample_s=done-queried,total_s=done-t,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    probabilities=values,sample_count=len(draws),metrics=s.metrics(),
                    localization=s.localization_metrics() if backend=='multiaxis' else None)
    except ValueError as exc:
        return dict(status='resource-refusal',reason=str(exc),elapsed_s=perf_counter()-t,
                    steps=s.steps,metrics=s.metrics(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    if len(sys.argv)>1:
        print(json.dumps(run(json.loads(sys.stdin.read()),sys.argv[1])));return
    rows=[]
    for family in ('hidden-rotation','hidden-readout'):
        for n in (8,16,32,64,128):
            f=fixture(family,n,558123+n+1000*(family=='hidden-readout'))
            row={'fixture':f,'analytic_probabilities':analytic(f)}
            for backend in ('r4','multiaxis'):
                try:
                    p=subprocess.run([sys.executable,__file__,backend],input=json.dumps(f),
                        capture_output=True,text=True,timeout=12,check=True)
                    row[backend]=json.loads(p.stdout)
                except subprocess.TimeoutExpired:row[backend]={'status':'whole-process-timeout','cap_s':12}
            if row['r4']['status']==row['multiaxis']['status']=='exact':
                row['total_speedup']=row['r4']['total_s']/row['multiaxis']['total_s']
            rows.append(row);print(family,n,row['r4']['status'],row['multiaxis']['status'],row.get('total_speedup'),flush=True)
            (ROOT/'docs/evidence/virtual-frame-r3/structural-benchmark.json').write_text(json.dumps({'scope':'fresh deterministic structural fixtures; exact analytic probability comparisons; one matched isolated process per arm','rows':rows},indent=2)+'\n')

if __name__=='__main__':main()
