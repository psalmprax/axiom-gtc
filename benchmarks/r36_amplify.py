"""Frozen R36 coherent-amplification benchmark; run from repository root."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import platform
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np

from axiom_gtc.amplitude_amplify_r36 import (
    SearchFamily, ExactOrbitTable, all_gates, identity, independent_rows,
    dense_amplify, orbit_amplify, orbit_coefficients, dense_measure,
    unknown_fraction_search, classical_random, classical_first,
)

ROOT=Path(__file__).resolve().parents[1]


def family(wires,length,seed,skew, *, gates=None,target=None):
    rng=random.Random(seed)
    gates=all_gates(wires) if gates is None else gates
    source=tuple(rng.randrange(len(gates)) for _ in range(length))
    target=independent_rows(wires,gates,source) if target is None else target
    weights=tuple(tuple(rng.randint(1,5) if skew else 1 for _ in gates) for _ in range(length))
    return SearchFamily(wires,gates,weights,target)


def frozen_panel():
    for i,seed in enumerate(range(36001,36013),1):
        if i<=4:
            yield family(3,4,seed,False),seed
        elif i<=8:
            yield family(3,6,seed,True),seed
        else:
            yield family(4,4,seed,bool(seed%2)),seed
    yield family(3,1,36013,False,target=identity(3)),36013
    yield family(2,1,36014,False,gates=((0,1),)),36014


def timed(fn,*args,**kwargs):
    start=time.perf_counter(); result=fn(*args,**kwargs)
    return result,time.perf_counter()-start


def storage_estimate(obj):
    """Deduplicated Python container payload, excluding allocator overhead."""
    seen=set()
    def visit(x):
        if id(x) in seen: return 0
        seen.add(id(x))
        size=sys.getsizeof(x)
        if isinstance(x,dict):
            size+=sum(visit(k)+visit(v) for k,v in x.items())
        elif isinstance(x,(tuple,list)):
            size+=sum(visit(v) for v in x)
        return size
    return visit(obj)


def run_case(fam,seed,case,dense=True):
    table,build=timed(ExactOrbitTable,fam)
    p=table.probability
    row={"case":case,"seed":seed,"wires":fam.wires,"length":fam.length,
         "gates":fam.gates,"weights":fam.weights,"target":fam.target,
         "candidates":fam.candidates,"marked":table.count,
         "probability":[p.numerator,p.denominator],"table_states":table.states,
         "table_transitions":table.transitions,
         "table_build_seconds":build,"table_estimated_bytes":storage_estimate(table.layers),
         "compact_orbit_coefficients_bytes":16}
    if p:
        direct,elapsed=timed(table.sample,True,random.Random(seed))
        assert fam.verify(direct)
        row["structured_classical"]={"word":direct,"sample_seconds":elapsed,
                                     "total_seconds":build+elapsed}
    if p<1:
        bad,elapsed=timed(table.sample,False,random.Random(seed))
        assert not fam.verify(bad)
        row["unmarked_control"]={"word":bad,"sample_seconds":elapsed}
    row["analytic_k15"],row["analytic_k15_seconds"]=timed(orbit_coefficients,float(p),15)
    if not dense:
        try:
            fam.dense_oracle()
        except ValueError as exc:
            row["dense_refusal"]=str(exc)
        else:
            raise AssertionError("scale probe unexpectedly admitted dense state")
        # No oracle count supplied to the scheduler; simulator uses exact table.
        row["scaled_unknown_search"]=unknown_fraction_search(fam,table.measure,37000+100*case)
        return row

    (initial,mask),oracle_time=timed(fam.dense_oracle)
    # Independent exhaustive control: direct basis truth-table predicate,
    # separate from the row-update mask constructor.
    from itertools import product
    control=np.fromiter((fam.verify(tuple(w)) for w in product(range(len(fam.gates)),repeat=fam.length)),
                        dtype=np.bool_,count=fam.candidates)
    assert np.array_equal(mask,control)
    assert int(mask.sum())==table.count
    dense_p=float(np.sum(np.abs(initial[mask])**2))
    assert abs(dense_p-float(p))<=1e-10
    errors=[];prob_errors=[];times={}
    for k in (0,1,2,3,7,15):
        actual,elapsed=timed(dense_amplify,initial,mask,k)
        compact=orbit_amplify(initial,mask,k)
        max_err=float(np.max(np.abs(actual-compact)))
        good,_=orbit_coefficients(float(p),k)
        prob_err=abs(float(np.sum(np.abs(actual[mask])**2))-good*good)
        assert max_err<=1e-10 and prob_err<=1e-10
        errors.append(max_err);prob_errors.append(prob_err);times[k]=elapsed
    first,first_time=timed(classical_first,fam)
    assert (first["word"] is not None)==bool(p)
    row.update(dense_oracle_seconds=oracle_time,dense_mask_build_predicates=fam.candidates,
               dense_vector_bytes=initial.nbytes,dense_mask_bytes=mask.nbytes,
               dense_k15_seconds=times[15],dense_build_plus_k15_seconds=oracle_time+times[15],
               max_coordinate_error=max(errors),max_probability_error=max(prob_errors),
               dense_prior_marked_mass=dense_p,first_classical={**first,"seconds":first_time})
    if p:
        trials=[]
        start=time.perf_counter()
        for trial in range(24):
            trial_seed=37000+100*case+trial
            # Actual dense coherent operations, not just sin² probability samples.
            q=unknown_fraction_search(fam,lambda k,rng:dense_measure(initial,mask,k,fam,rng),trial_seed)
            c=classical_random(fam,trial_seed,q["phase_queries"]+q["checks"])
            trials.append({"seed":trial_seed,"quantum":q,"classical":c})
        row["trial_seconds"]=time.perf_counter()-start
        row["trials"]=trials
        row["quantum_success"]=sum(x["quantum"]["success"] for x in trials)
        row["classical_success"]=sum(x["classical"]["success"] for x in trials)
        row["median_quantum_queries"]=statistics.median(x["quantum"]["phase_queries"]+x["quantum"]["checks"] for x in trials)
        row["median_classical_queries"]=statistics.median(x["classical"]["queries"] for x in trials)
    else:
        row["unknown_fraction_empty_control"]=unknown_fraction_search(fam,lambda k,rng:dense_measure(initial,mask,k,fam,rng),seed)
        assert not row["unknown_fraction_empty_control"]["success"]
    return row


def main(output):
    rows=[]
    for case,(fam,seed) in enumerate(frozen_panel(),1):
        row=run_case(fam,seed,case)
        rows.append(row)
        print(f"case {case}: N={fam.candidates:,} marks={row['marked']:,} coordinate={row['max_coordinate_error']:.3g} "
              f"Q/C={row.get('quantum_success')}/{row.get('classical_success')}",flush=True)
    for case,(w,l,seed) in enumerate(((3,12,36101),(4,8,36102)),15):
        fam=family(w,l,seed,True)
        row=run_case(fam,seed,case,dense=False)
        rows.append(row)
        print(f"scale {case}: N={fam.candidates:,}, marks={row['marked']:,}, DP states={row['table_states']:,}",flush=True)
    scope={"protocol_sha256":hashlib.sha256((ROOT/"docs/R36_AMPLIFY_PROTOCOL.md").read_bytes()).hexdigest(),
           "implementation_sha256":hashlib.sha256((ROOT/"src/axiom_gtc/amplitude_amplify_r36.py").read_bytes()).hexdigest(),
           "python":platform.python_version(),"numpy":np.__version__,"machine":platform.machine(),
           "base":"d6e0701739f656cbf6621bc8d2aef46f31ce4aa4"}
    result={"scope":scope,"cases":rows}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(output,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"docs/evidence/r36-amplify/receipt.json")
    main(p.parse_args().output)
