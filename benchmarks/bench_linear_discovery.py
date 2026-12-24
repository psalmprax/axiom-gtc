"""Fixed calibration/holdout study: observation-only recurrence synthesis.

Use exact finite-field systems, a separately checked all-index proof, five
execution routes with a shared horizon, and held-out cost model selection.
"""
import argparse
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns
import numpy as np
from scientia_x.linear_discovery import discover
from metrology.linear_certificate import check, replay, cache_assessment
from axiom_gtc.linear_jump import (P,prepare_matrix,prepare_powers,dense_jump,
                                   cached_jump,polynomial_jump,bostan_mori,
                                   prepare_compact,compact_jump,cache_bytes)
from axiom_loop.investigation.linear_route import ARMS,compare

# Frozen before generating or timing anything. Rank is only a fixture
# parameter; the inference engine sees the scalar sequence, not this label.
# Follow-up suite, disjoint from the initial four-route pilot.
CAL=(("rank",20,2,201),("rank",36,5,202),("dense",20,0,203),
     ("dense",36,0,204),("rank",72,10,205),("dense",72,0,206))
TEST=(("rank",28,3,301),("rank",52,6,302),("rank",120,8,303),
      ("dense",52,0,304),("dense",100,0,305),("triangular",84,0,306))
TRIALS=3


def fixture(spec):
    family,d,r,seed=spec
    rng=np.random.default_rng(seed)
    if family=="rank":
        L=rng.integers(0,P,(d,r),dtype=np.int64)
        R=rng.integers(0,P,(r,d),dtype=np.int64)
        A=(L@R)%P
        A[np.diag_indices(d)]=(A.diagonal()+int(rng.integers(1,P)))%P
    else:
        A=rng.integers(0,P,(d,d),dtype=np.int64)
        if family=="triangular":
            A=np.triu(A)
    return dict(matrix=A.tolist(),left=rng.integers(0,P,d).tolist(),
                right=rng.integers(0,P,d).tolist(),modulus=P)


def observe(prepared,count):
    A,u,v=prepared
    observations=[]
    for _ in range(count):
        observations.append(int(u@v%P))
        v=A@v%P
    return observations


def indexes(spec):
    seed=spec[-1]
    return (3,10**6+seed,2**40+seed)


def arms(prepared,cache,candidate,compact):
    return dict(dense=lambda n:dense_jump(prepared,n),
                cached=lambda n:cached_jump(cache,n),
                polynomial=lambda n:polynomial_jump(candidate,n),
                bostan=lambda n:bostan_mori(candidate,n),
                compact=lambda n:compact_jump(compact,n))


def experiment(spec,label):
    system=fixture(spec)
    d=spec[1];case=f"{label}-{spec[-1]}"
    t=perf_counter_ns()
    prepared=prepare_matrix(system)
    prepare_ns=perf_counter_ns()-t
    t=perf_counter_ns()
    observations=observe(prepared,2*d+8)
    candidate=discover(observations)
    discovery_ns=perf_counter_ns()-t
    t=perf_counter_ns()
    proof=check(system,candidate)
    proof_ns=perf_counter_ns()-t
    t=perf_counter_ns()
    cache=prepare_powers(prepared,max(indexes(spec)).bit_length())
    cache_ns=perf_counter_ns()-t
    t=perf_counter_ns()
    compact=prepare_compact(candidate,max(indexes(spec)).bit_length())
    compact_ns=perf_counter_ns()-t
    memory=dict(cached=cache_bytes(cache),compact=(cache_bytes(compact[0]) if compact[0] else 0)+compact[1].nbytes)
    methods=arms(prepared,cache,candidate,compact)
    rows=[]
    for n in indexes(spec):
        measurements={a:[] for a in ARMS}
        outputs={}
        order=list(ARMS)
        random.Random(spec[-1]+n).shuffle(order)
        for i in range(TRIALS):
            for a in order[i:]+order[:i]:
                t=perf_counter_ns()
                result=methods[a](n)
                elapsed=perf_counter_ns()-t
                measurements[a].append(elapsed)
                if a in outputs and outputs[a]!=result:
                    raise ArithmeticError("nonrepeatable output")
                outputs[a]=result
        if len(set(outputs.values()))!=1:
            raise ArithmeticError("execution mismatch")
        rows.append(dict(case=case,family=spec[0],dimension=d,order=len(candidate["lag"]),
                         index=n,ns=measurements,outputs=outputs,order_base=order))
    return dict(spec=list(spec),case=case,observations=observations,candidate=candidate,
                proof=proof,prepare_ns=prepare_ns,discovery_ns=discovery_ns,
                proof_ns=proof_ns,cache_ns=cache_ns,compact_ns=compact_ns,cache_bytes=memory,rows=rows)


def negative():
    # A shift register produces 12 initial zero observations but eventually
    # a visible impulse. Inference alone would falsely conclude all-zero.
    d=20
    s=dict(modulus=P,matrix=[[int(i==j+1) for j in range(d)] for i in range(d)],
           left=[0]*(d-1)+[1],right=[1]+[0]*(d-1))
    value=observe(prepare_matrix(s),12)
    c=discover(value)
    try:
        check(s,c)
    except ValueError as exc:
        return dict(observed=value,proposed=c,rejected=True,reason=str(exc),
                    true_value_at_19=dense_jump(prepare_matrix(s),19))
    raise ArithmeticError("false all-index proof accepted")


def setup_totals(records):
    out={}
    for r in records:
        costs={a:sum(median(row["ns"][a]) for row in r["rows"]) for a in ARMS}
        setup=dict(dense=r["prepare_ns"],cached=r["prepare_ns"]+r["cache_ns"],
                   polynomial=r["prepare_ns"]+r["discovery_ns"]+r["proof_ns"],
                   bostan=r["prepare_ns"]+r["discovery_ns"]+r["proof_ns"],
                   compact=r["prepare_ns"]+r["discovery_ns"]+r["proof_ns"]+r["compact_ns"])
        out[r["case"]]=dict(query_ns=costs,setup_ns=setup,
                            total_ns={a:costs[a]+setup[a] for a in ARMS})
    return out


def flat(records):
    return [row for r in records for row in r["rows"]]


def run():
    cal=[experiment(s,"cal") for s in CAL]
    test=[experiment(s,"test") for s in TEST]
    return dict(version=2,calibration=cal,heldout=test,
                selection=compare(flat(cal),flat(test)),setup=setup_totals(test),
                negative_control=negative(),cache_assessment={r["case"]:cache_assessment(r) for r in test})


def verify(report):
    """Recompute all finite-field receipts and decisions, not recorded clocks."""
    if report["version"]!=2:
        raise ValueError("unsupported schema")
    for group,specs,label in ((report["calibration"],CAL,"cal"),(report["heldout"],TEST,"test")):
        if [tuple(r["spec"]) for r in group]!=list(specs):
            raise ValueError("changed fixture protocol")
        for r in group:
            spec=tuple(r["spec"])
            d,seed=spec[1],spec[-1]
            case=f"{label}-{seed}"
            prepared=prepare_matrix(fixture(spec))
            obs=observe(prepared,2*d+8)
            if r["case"]!=case or r["observations"]!=obs or r["candidate"]!=discover(obs):
                raise ValueError("changed observations")
            proof=r["proof"];c=r["candidate"]
            replay(fixture(spec),c,proof)
            if any(type(r[k]) is not int or r[k]<=0 for k in
                   ("prepare_ns","discovery_ns","proof_ns","cache_ns","compact_ns")):
                raise ValueError("invalid setup time")
            if [x["index"] for x in r["rows"]]!=list(indexes(spec)):
                raise ValueError("changed indexes")
            cache=prepare_powers(prepared,max(indexes(spec)).bit_length())
            compact=prepare_compact(c,max(indexes(spec)).bit_length())
            expected_bytes=dict(cached=cache_bytes(cache),compact=(cache_bytes(compact[0]) if compact[0] else 0)+compact[1].nbytes)
            if r["cache_bytes"]!=expected_bytes:
                raise ValueError("cache accounting mismatch")
            methods=arms(prepared,cache,c,compact)
            for x in r["rows"]:
                n=x["index"]
                order=list(ARMS)
                random.Random(seed+n).shuffle(order)
                if (x["case"],x["family"],x["dimension"],x["order"],x["order_base"])!=(
                        case,spec[0],d,len(c["lag"]),order):
                    raise ValueError("changed workload")
                outputs={a:methods[a](n) for a in ARMS}
                if len(set(outputs.values()))!=1 or x["outputs"]!=outputs:
                    raise ValueError("output mismatch")
    if (report["selection"]!=compare(flat(report["calibration"]),flat(report["heldout"]))
            or report["setup"]!=setup_totals(report["heldout"])
            or report["negative_control"]!=negative()
            or report["cache_assessment"]!={r["case"]:cache_assessment(r) for r in report["heldout"]}):
        raise ValueError("changed decision")
    return dict(status="consistent",cases=len(CAL)+len(TEST),queries=(len(CAL)+len(TEST))*3,
                proof_scope="all indices over the declared prime field",
                performance="local measurements, not hardware attestation",
                promoted=report["selection"]["promoted"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    if a.replay:
        report=json.loads(a.output.read_text())
    else:
        report=run()
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(verify(report),indent=2))
