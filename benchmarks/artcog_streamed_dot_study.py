"""Synthetic streamed versus materialized exact dot measurement."""
import json
import statistics
import time
import tracemalloc
import numpy as np
from benchmarks.artcog_lossless import pack_words, unpack_words, exact_dot_integers
from benchmarks.artcog_streamed_dot import streamed_exact_matvec

def materialized(p,v):
    return [exact_dot_integers(row,v)[0] for row in unpack_words(p)],-266

def study():
    rng=np.random.default_rng(2512);rows=256;cols=512
    w=(rng.integers(118,130,(rows,cols),dtype=np.uint16)<<7)|rng.integers(0,128,(rows,cols),dtype=np.uint16)|(rng.integers(0,2,(rows,cols),dtype=np.uint16)<<15)
    p=pack_words(w);v=w[0].copy()
    arms={"streamed":streamed_exact_matvec,"materialized":materialized}
    ref=materialized(p,v)
    results={name:{"times_ms":[]} for name in arms}
    for r in range(5):
        for name in (("streamed","materialized") if r%2==0 else ("materialized","streamed")):
            t=time.perf_counter_ns();y=arms[name](p,v);ms=(time.perf_counter_ns()-t)/1e6
            assert y==ref
            results[name]["times_ms"].append(ms)
    for name in arms:
        tracemalloc.start();y=arms[name](p,v);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        assert y==ref
        results[name]["traced_peak_bytes"]=peak
        results[name]["median_ms"]=statistics.median(results[name]["times_ms"])
    return {"mode":"synthetic_cpu_exact_dot","shape":[rows,cols],"raw_bytes":w.nbytes,
            "encoded_bytes":len(p),"results":results,"decoded_block_upper_bytes":8192,
            "note":"Timed exact dot plus decoding; traced Python allocations separately, not RSS. Packed weights and shared input excluded from peaks."}

if __name__=="__main__":
    print(json.dumps(study(),indent=2))
