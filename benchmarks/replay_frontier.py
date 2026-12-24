"""Recompute finite proof and decision receipts; not hardware attestation."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from scientia_x.series_discovery import partitions, discover, evaluate as evaluate_series
from metrology.series_audit import prove
from metrology.causal_audit import verify_graph
from metrology.graph_admission import admit
from metrology.device_certificate import certify
from axiom_loop.investigation.runner_transfer import evaluate, replay_guard, calibrated_transfer


def normalized(value):
    return json.loads(json.dumps(value,allow_nan=False))


def require(condition, label):
    if not condition:
        raise ValueError(f"receipt mismatch: {label}")


def replay(directory):
    def read(name):
        return json.loads((directory/f"{name}.json").read_text())
    reports=[read(f"large-{i}") for i in range(4)]
    result=admit(reports[:3])
    require(result==read("admission"),"recursive promotion")
    for report in reports:
        for record in report["records"]:
            verify_graph(report["batch"],record["plan"])
            require(record["compute_seconds"]==sum(record["ns"])/1e9,"compute time")
    negative=reports[3]
    require(len(negative["records"][0]["plan"]["nodes"])==
            len(negative["records"][1]["plan"]["nodes"]),"no-overlap control")
    s=read("series")
    seed=partitions(s["observed_degree"])
    branches=discover(seed)
    spec=normalized([asdict(b) for b in branches])
    degree=s["proof"]["degree"]
    require(spec==s["branches"] and prove(spec,degree)==s["proof"],"finite recurrence")
    values=evaluate_series(branches,degree)
    require(values==partitions(degree),"exact coefficients")
    require(sha256(json.dumps(values).encode()).hexdigest()==s["values_sha256"],"partition hash")
    claims=[]
    for prime in (5,7,11,13,17,19):
        for residue in range(prime):
            rows=values[residue::prime]
            if all(x%prime==0 for x in seed[residue::prime]) and rows:
                claims.append(dict(modulus=prime,residue=residue,checked=len(rows),
                                   all_hold=all(x%prime==0 for x in rows)))
    require(claims==s["congruences"],"congruence observations")
    require(s["speedup"]==median(s["timings"]["baseline"])/median(s["timings"]["recurrence"]),"series timing")
    jobs,transfer=read("cpu_profiles"),read("transfer")
    source=evaluate(jobs)
    require(normalized(source)==transfer["analysis"],"source-only transfer")
    require(normalized(replay_guard(jobs,source))==transfer["vetoes"],"target rejection")
    calibrated=calibrated_transfer(jobs)
    require(normalized(calibrated)==transfer["calibrated"],"calibrated transfer")
    wall=read("end_to_end")
    require(wall["origin"]=="generated" and wall["parameters"]==reports[0]["parameters"]
            and len(wall["rows"])==2 and [r["order"] for r in wall["rows"]]==
            [["dense","common"],["common","dense"]],"standalone protocol")
    ratios=[]
    for r in wall["rows"]:
        require(r["hashes"]["dense"]==r["hashes"]["common"] and
                0<r["compute"]["dense"]<=r["times"]["dense"] and
                0<r["compute"]["common"]<=r["times"]["common"],"standalone comparison")
        ratios.append(r["times"]["dense"]/r["times"]["common"])
    require(wall["speedup"]==median(ratios),"standalone median")
    gpu=read("gpu")
    if gpu["status"]=="unavailable":
        require(gpu["speedup"] is None,"unavailable measurement")
        device="unavailable"
    else:
        device=certify(gpu["reports"])
        require(device==gpu["verdict"] and gpu["status"]==
                ("passed" if device["passed"] else "below_target"),"device verdict")
    return dict(status="consistent",scope="records and finite mathematical proof, not clock/device authentication",
                selected=result["selected"],series_degree=degree,series_speedup=s["speedup"],
                standalone_speedup=wall["speedup"],workers=len(jobs),
                source_only_consistent=source["consistent"],
                calibrated_consistent=calibrated["consistent"],gpu=device)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    output=json.dumps(replay(a.directory),indent=2,allow_nan=False)+"\n"
    if a.output:
        a.output.write_text(output)
    print(output,end="")
