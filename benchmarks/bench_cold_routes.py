"""Compare complete query workloads including setup, probing, certification and routing."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from bench_linear_discovery import fixture,observe
from scientia_x.linear_discovery import discover
from metrology.linear_certificate import check
from axiom_gtc.linear_jump import prepare_matrix,prepare_powers,cached_jump,dense_jump,prepare_compact,compact_jump
from axiom_loop.investigation.setup_routing import fit,select,ROUTES


def probe(matrix):
    try:
        return discover(observe(matrix,32))
    except ValueError:
        return None


def execute(system,queries,requested,model):
    prepared = prepare_matrix(system)
    dimension = len(prepared[0])
    horizon = max(queries).bit_length()
    route = requested
    candidate = None
    if requested in ("certified","heuristic","learned"):
        candidate = probe(prepared)
        order = None if candidate is None else len(candidate["lag"])
        if requested=="learned":
            route = select(model,dimension,order,len(queries),horizon)
        elif requested=="heuristic":
            route = ("certified" if order is not None and order<dimension else
                     "direct" if len(queries)==1 else "dense_cache")
        if route=="certified":
            if candidate is None:
                route = "dense_cache"
            else:
                try:
                    check(system,candidate)
                except ValueError:
                    route = "dense_cache"
    if route=="certified":
        cache = prepare_compact(candidate,horizon)
        return route,[compact_jump(cache,q) for q in queries]
    if route=="direct":
        return route,[dense_jump(prepared,q) for q in queries]
    cache = prepare_powers(prepared,horizon)
    return route,[cached_jump(cache,q) for q in queries]


def study(specs,model,transfer_model=None):
    rows = []
    for spec in specs:
        system = fixture(spec)
        # Used only to label calibration features. Timed adaptive arms
        # independently acquire the same features inside execute().
        candidate = probe(prepare_matrix(system))
        order = None if candidate is None else len(candidate["lag"])
        rng = np.random.default_rng(spec[-1])
        for count in (1,16,256):
            queries = rng.integers(2**30,2**31,count).tolist()
            names = list(ROUTES)+(["heuristic","learned"] if model is not None else [])
            if transfer_model is not None:
                names.append("transferred")
            samples = {name:[] for name in names}
            selections = {}
            reference = None
            for _ in range(3):
                rng.shuffle(names)
                for name in names:
                    tick = perf_counter_ns()
                    if name=="transferred":
                        choice,values = execute(system,queries,"learned",transfer_model)
                    else:
                        choice,values = execute(system,queries,name,model)
                    samples[name].append(perf_counter_ns()-tick)
                    if reference is None:
                        reference=values
                    if values!=reference:
                        raise ArithmeticError("query outputs differ")
                    selections[name]=choice
            valid = [name for name in ROUTES if name!="certified" or selections[name]=="certified"]
            rows.append(dict(spec=spec,features=[spec[1],order,count,31],ns=samples,selected=selections,
                             output_sha256=hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
                             train_cost_ns={name:median(samples[name]) for name in valid}))
    return rows


def fingerprint():
    import inspect
    modules = [fixture,observe,discover,check,prepare_matrix,fit,run]
    return {f.__module__+":"+f.__name__:hashlib.sha256(
        Path(inspect.getsourcefile(f)).read_bytes()).hexdigest() for f in modules}


def run(transfer=None):
    if transfer is not None:
        if transfer["architecture"]==platform.machine() or transfer["sources"]!=fingerprint():
            raise ValueError("transfer requires distinct architectures and identical benchmark sources")
        transfer_model=fit(transfer["calibration"])
    else:
        transfer_model=None
    calibration = study([("rank",24,2,411),("dense",24,0,412),("rank",40,6,413),
                         ("dense",40,0,414),("rank",72,9,415),("dense",72,0,416)],None)
    tick = perf_counter_ns()
    model = fit(calibration)
    fit_ns = perf_counter_ns()-tick
    heldout = study([("rank",32,4,511),("dense",32,0,512),("rank",52,7,513),
                     ("dense",52,0,514),("rank",88,10,515),("triangular",88,0,516)],model,transfer_model)
    competitors = ["direct","dense_cache","certified","heuristic"]
    def ratios(rows):
        total = sum(median(row["ns"]["learned"]) for row in rows)
        return {name:sum(median(row["ns"][name]) for row in rows)/total for name in competitors}
    per_system = {str(seed):ratios([row for row in heldout if row["spec"][-1]==seed])
                  for seed in range(511,517)}
    proof_trials=[]
    for spec in (("rank",120,8,303),("dense",100,0,305)):
        system=fixture(spec)
        candidate=discover(observe(prepare_matrix(system),2*spec[1]+8))
        times={"python":[],"numpy":[]}
        receipts=[]
        for i in range(5):
            for backend in (("python","numpy") if i%2==0 else ("numpy","python")):
                tick=perf_counter_ns()
                receipts.append(check(system,candidate,backend=backend))
                times[backend].append(perf_counter_ns()-tick)
        if any(receipt!=receipts[0] for receipt in receipts):
            raise ArithmeticError("proof mismatch")
        proof_trials.append(dict(spec=spec,ns=times,receipt=receipts[0],
                                 speedup=median(times["python"])/median(times["numpy"])))
    transfer_result = None
    if transfer is not None:
        if [(r["spec"],r["features"],r["output_sha256"]) for r in heldout]!=[
                (r["spec"],r["features"],r["output_sha256"]) for r in transfer["heldout"]]:
            raise ValueError("cross-architecture output mismatch")
        total=sum(median(r["ns"]["transferred"]) for r in heldout)
        transfer_result=dict(source=transfer["architecture"],target=platform.machine(),
                             ratios={name:sum(median(r["ns"][name]) for r in heldout)/total
                                     for name in competitors+["learned"]})
    return dict(architecture=platform.machine(),sources=fingerprint(),transfer=transfer_result,
                cpu=next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith(("model name","Hardware"))),platform.machine()) if Path("/proc/cpuinfo").exists() else platform.processor(),
                numpy=np.__version__,calibration=calibration,model=model,fit_ns=fit_ns,
                heldout=heldout,ratios=ratios(heldout),per_system=per_system,
                calibration_wall_ns=sum(sum(map(sum,row["ns"].values())) for row in calibration),
                promoted=all(min(r.values())>=1.03 for r in per_system.values()),proof_trials=proof_trials)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--transfer",type=Path)
    args=p.parse_args()
    source=json.loads(args.transfer.read_text()) if args.transfer else None
    args.output.write_text(json.dumps(run(source),indent=2,allow_nan=False)+"\n")
