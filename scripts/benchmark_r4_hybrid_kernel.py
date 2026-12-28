"""Paired same-flag isolated readout timing; no held-out labels."""
import argparse,ctypes as C,hashlib,json,random,statistics,time
from pathlib import Path
import numpy as np
from axiom_gtc.frozen_pauli_readout import NativeFrozenReadout
from axiom_gtc.lifetime_pauli_readout import LifetimeFrozenReadout,DAGFrozenReadout,UnrolledDAGFrozenReadout
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--library',required=True);p.add_argument('--unrolled-library',required=True);p.add_argument('--control-library',required=True);p.add_argument('--out',required=True);a=p.parse_args();rows=[]
 for folder in ('qtransformer-checkpoints','qtransformer-native','qtransformer-sparse','qtransformer-sparse-second'):
  f=next((ROOT/'benchmarks/data'/folder).glob('hybrid-matched-*.npz'));w=np.load(f);theta=w['block2.ffn.circuit.theta'];projection=w['block2.ffn.qout.weight' if 'block2.ffn.qout.weight' in w else 'block2.ffn.output.weight'];base=NativeFrozenReadout(theta,projection);control=NativeFrozenReadout(theta,projection);control.lib=C.CDLL(str(Path(a.control_library).resolve()));control.fn=control.lib.monomial_trie;control.fn.argtypes=base.fn.argtypes;control.fn.restype=C.c_int
  arms={'R11-pinned':base,'R11-rebuilt-same-flags':control,'R4-slot-native':LifetimeFrozenReadout(theta,projection,a.library),'R4-DAG-native':DAGFrozenReadout(theta,projection,a.library),'R4-DAG-unrolled':UnrolledDAGFrozenReadout(theta,projection,a.unrolled_library)}
  x=np.random.default_rng(3492).uniform(-1,1,(384,8));truth=base(x);errors={k:float(np.max(abs(f(x)-truth))) for k,f in arms.items()};assert max(errors.values())<1e-10
  times={k:[] for k in arms};rng=random.Random(920041)
  for i in range(41):
   names=list(arms);rng.shuffle(names)
   for k in names:
    s=time.perf_counter();arms[k](x);times[k].append(time.perf_counter()-s)
  med={k:statistics.median(v) for k,v in times.items()};ratio=[a/b for a,b in zip(times['R11-rebuilt-same-flags'],times['R4-DAG-unrolled'])];rows.append(dict(folder=folder,rows=384,median_s=med,raw_times=times,paired_median_speedup=statistics.median(ratio),wins=sum(r>1 for r in ratio),max_abs_error=errors));print(folder,'speed',statistics.median(ratio),'wins',sum(r>1 for r in ratio),flush=True)
 Path(a.out).write_text(json.dumps(dict(scope='isolated numerical ideal readout; 41 interleaved calls at synthetic 384 hidden rows; all C files rebuilt with cc -O3 -fPIC -shared',rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
