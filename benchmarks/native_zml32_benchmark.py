"""Exact whole-table cross-check and matched native packed Z ML measurements."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import random
import statistics
import time
import tracemalloc
import numpy as np
from axiom_gtc.highrate_css64 import highrate_css64
from axiom_gtc.parity_highrate_css64 import parity_highrate_css64
from axiom_gtc.parity_wide_css64 import WIDE_TARGET_MASK
from axiom_gtc.packed_z_ml import PackedZML
from axiom_gtc.native_zml32 import NativePackedZML,NATIVE_LIBRARY,NATIVE_SHA256,_load

ROOT=Path(__file__).resolve().parents[1];SEED=261226;MISSING=np.uint64((1<<64)-1)


def timed(f):
    start=time.perf_counter();v=f();return v,time.perf_counter()-start

def setup(factory,native=False):
    times=[];d=None
    for _ in range(3):
        if native and d is not None:d.close()
        d,t=timed(factory);times.append(t)
    tracemalloc.start();copy=factory();current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    r={'setup_trials_seconds':times,'setup_median_seconds':statistics.median(times),'incremental_python_traced_retained_bytes':current,'incremental_python_traced_peak_bytes':peak,'retained_table_bytes':d.retained_table_bytes}
    if native:r.update({'native_context_bytes':d.context_bytes,'native_setup_heap_payload_bytes':d.setup_heap_payload_bytes,'retained_python_plus_native_bytes':current+d.context_bytes});copy.close()
    return d,r

def exact_check(code,py,native):
    table=native.table_masks();np.testing.assert_array_equal(py._table,table)
    for key in ('patterns','syndromes','logical_classes','failure_units'):assert getattr(py,key)==getattr(native,key)
    return {'table_entries':len(table),'observed_syndromes':native.syndromes,'missing_syndromes':int((table==MISSING).sum()),'all_physical_representatives_identical':True,'full_logical_classes':native.logical_classes,'patterns':native.patterns,'failure_units':native.failure_units,'total_units':native.total_units,'expanded_table_sha256':hashlib.sha256(table.astype('<u8',copy=False).tobytes()).hexdigest()}

def independent_oracle(code,native):
    """Independent Python dictionary; different key layout and no sort/radix path."""
    start=time.perf_counter();bits=len(code.sx);mask=(1<<bits)-1
    cols=[sum(((row>>q)&1)<<i for i,row in enumerate(code.sx+code.lx)) for q in range(64)]
    entries={};total=0
    for w in range(5):
        units=9999**(4-w)
        for ps in combinations(range(64),w):
            sig=word=0
            for q in ps:sig^=cols[q];word|=1<<q
            if sig in entries:entries[sig][0]+=units
            else:entries[sig]=[units,word]
            total+=units
    winners={};win_sum=0
    for sig,(mass,word) in entries.items():
        syn=sig&mask;char=sig>>bits;prev=winners.get(syn)
        if prev is None or (-mass,char)<(-prev[0],prev[1]):winners[syn]=(mass,char,word)
    table=np.full(1<<bits,MISSING,np.uint64)
    for syn,(mass,char,word) in winners.items():
        table[syn]=word;win_sum+=mass
        assert code.syndrome(0,word)[1]==syn and code.logical_masks(0,word)[1]==char
    np.testing.assert_array_equal(table,native.table_masks());assert total-win_sum==native.failure_units and len(entries)==native.logical_classes
    return {'dictionary_full_logical_classes':len(entries),'observed_syndromes':len(winners),'failure_units':total-win_sum,'total_units':total,'winner_masks_all_identical':True,'seconds':time.perf_counter()-start}

def scalar_array(decoder,syn):
    out=np.zeros(len(syn),np.uint64);valid=np.zeros(len(syn),bool)
    for i,s in enumerate(syn):
        rep=decoder.representative(int(s))
        if rep is not None:out[i]=rep;valid[i]=True
    return out,valid

def vectorized_reference(decoder,syn):
    raw=decoder._table[syn];valid=raw!=MISSING
    return np.where(valid,raw,np.uint64(0)),valid

def panel(code,py,native):
    r=random.Random(SEED);n=8192;errors=[sum(1<<p for p in r.sample(range(64),i%7)) for i in range(n)];syn=np.array([code.syndrome(0,z)[1] if i%2 else r.randrange(1<<len(code.sx)) for i,z in enumerate(errors)],np.uint64)
    methods={'python_scalar':lambda:scalar_array(py,syn),'python_vectorized_table':lambda:vectorized_reference(py,syn),'native_scalar':lambda:scalar_array(native,syn),'native_batch':lambda:native.representative_batch(syn)}
    ref=methods['python_scalar']();times={k:[] for k in methods};names=list(methods)
    for j in range(5):
        order=names[j%len(names):]+names[:j%len(names)];order=order[::-1] if j%2 else order
        for k in order:
            out,t=timed(methods[k]);np.testing.assert_array_equal(ref[0],out[0]);np.testing.assert_array_equal(ref[1],out[1]);times[k].append(t)
    m={k:statistics.median(v) for k,v in times.items()}
    return {'queries':n,'admitted':int(ref[1].sum()),'abstentions':int(n-ref[1].sum()),'trial_seconds':times,'median_seconds':m,'speedup_vs_python_scalar':{k:m['python_scalar']/v for k,v in m.items()},'native_batch_vs_python_vectorized_speedup':m['python_vectorized_table']/m['native_batch'],'all_outputs_identical':True}

def run():
    _,load_seconds=timed(_load);code=parity_highrate_css64(WIDE_TARGET_MASK);py,ps=setup(lambda:PackedZML(code));native,ns=setup(lambda:NativePackedZML(code),True)
    exact=exact_check(code,py,native);independent=independent_oracle(code,native);warm=panel(code,py,native);native.close()
    controls=[]
    for t in (None,5123,127,255):
        c=highrate_css64() if t is None else parity_highrate_css64(t);p=PackedZML(c)
        with NativePackedZML(c) as d:controls.append({'target_mask':t,**exact_check(c,p,d)})
    files=['src/axiom_gtc/native_zml32.py','src/axiom_gtc/packed_z_ml.py','src/axiom_gtc/parity_highrate_css64.py','src/axiom_gtc/parity_wide_css64.py','native/zml32/zml32.c','native/zml32/build.sh','native/zml32/bin/linux-x86_64/libzml32.so','benchmarks/native_zml32_benchmark.py','benchmarks/data/qec64-parity-wide.json']
    return {'source_GTC_commit':'99d432925ba74084942c191dd85f07a0e3bee0d7','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},'target_graph_mask':WIDE_TARGET_MASK,'seed':SEED,'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),'native_binary_sha256':NATIVE_SHA256,'native_binary_bytes':NATIVE_LIBRARY.stat().st_size,'native_verified_load_seconds':load_seconds,'setup':{'python':ps,'native':ns,'setup_speedup':ps['setup_median_seconds']/ns['setup_median_seconds'],'retained_table_reduction':1-ns['retained_table_bytes']/ps['retained_table_bytes']},'exact_whole_table':exact,'independent_dictionary_oracle':independent,'warm_query_panel':warm,'generic_graph_controls':controls,'scope':'Same exact truncated weight<=4 biased Z ML aggregation, full logical character, deterministic first representative and lowest logical character ties. Native 32-bit entries encode four positions plus length. Native setup heap payload is explicit allocated table/context/radix buffers, excludes allocator and stack; Python tracemalloc separate and no full-process RSS claim. Warm scalar and batch outputs include arrays and validity, strong direct NumPy vectorized baseline included. No claim above weight4 or physical hardware advantage.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2)+'\n')
