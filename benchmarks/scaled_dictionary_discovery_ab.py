"""Reproducible A/B of proportional-row discovery against a trusted Git revision.

Run from the repository root with PYTHONPATH=src. The baseline revision is
executed as Python code: use only a trusted revision of this repository.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
import types
import numpy as np
import axiom_gtc.global_structure as current


def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',default='05e035144d07475919eee46720cc194a8d02e4da');p.add_argument('--rounds',type=int,default=11);a=p.parse_args()
    if not 3<=a.rounds<=99:raise ValueError('rounds')
    baseline=subprocess.check_output(['git','rev-parse','--verify',a.baseline+'^{commit}'],text=True).strip()
    old=types.ModuleType('axiom_gtc._baseline_structure');sys.modules[old.__name__]=old
    exec(subprocess.check_output(['git','show',baseline+':src/axiom_gtc/global_structure.py'],text=True),old.__dict__)
    rng=np.random.default_rng(42)
    for o,n,structured in [(513,256,True),(1024,1024,True),(256,4096,True),(4096,256,True),(1024,1024,False)]:
        base=rng.integers(-4,5,(32,n),dtype=np.int16);base[:,0]=1
        w=(base[np.arange(o)%32]*rng.integers(-31,32,(o,1),dtype=np.int16)).astype(np.int8) if structured else rng.integers(-128,128,(o,n),dtype=np.int8)
        w[0]=0;w[1]=0;w[1,:2]=[-128,1]
        a0=old.discover_scaled_dictionary(w);b=current.discover_scaled_dictionary(w)
        assert (a0 is None)==(b is None)
        if a0 is not None:
            assert all(np.array_equal(getattr(a0,k),getattr(b,k)) for k in ('rows','index','scale'))
            assert current.verify_scaled_dictionary(b,w)
        times=[[],[]]
        for i in range(a.rounds):
            for k in (i%2,1-i%2):
                fn=(old.discover_scaled_dictionary,current.discover_scaled_dictionary)[k]
                t=time.perf_counter_ns();fn(w);times[k].append(time.perf_counter_ns()-t)
        x,y=map(statistics.median,times)
        print(json.dumps(dict(baseline=baseline,shape=[o,n],structured=structured,baseline_median_ns=x,current_median_ns=y,speedup=x/y,bytes=None if b is None else b.bytes,rounds=a.rounds,identical_representation=True)))

if __name__=='__main__':main()
