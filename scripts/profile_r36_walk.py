"""Equal-work Python/NumPy traced allocations, separate from algorithm receipts."""
import argparse,gc,json,time,tracemalloc
from pathlib import Path
import numpy as np
from axiom_gtc.r36_walk import BlockOracle,DenseWalk,OrbitWalk
ROOT=Path(__file__).resolve().parents[1]

def profile(cls,oracle,steps=8):
    gc.collect();tracemalloc.start();begin=time.perf_counter();engine=cls(oracle);s=engine.initial();setup=time.perf_counter()-begin;setup_current,setup_peak=tracemalloc.get_traced_memory();tracemalloc.reset_peak();begin=time.perf_counter()
    for _ in range(steps):s=engine.step(s)
    elapsed=time.perf_counter()-begin;current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return {'steps':steps,'setup_seconds_traced':setup,'setup_current_bytes':setup_current,'setup_peak_bytes':setup_peak,'stepping_seconds_traced':elapsed,'stepping_current_bytes':current,'stepping_peak_bytes':peak,'explicit_state_bytes':s.nbytes}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
    proto=json.loads((ROOT/'docs/evidence/r36_walk/protocol.json').read_text())
    for key in ('single-14','constraint-64'):
        c=next(x for x in proto['cases'] if x['id']==key);o=BlockOracle(tuple(c['groups']),c['anchor'],frozenset(map(tuple,c['marked'])));r={'id':key,'orbit':profile(OrbitWalk,o)}
        if o.n<=14:r['dense']=profile(DenseWalk,o)
        rows.append(r)
    a.out.write_text(json.dumps({'scope':'Local Python-traced allocations including Python metadata and NumPy tracemalloc-registered buffers; not total process RSS, no hardware memory claim or comparison against optimized sparse/tensor simulators. Fixed eight steps with same initial state.','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
