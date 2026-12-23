"""Run the three consumers against one explicit GTC scoring backend.

Provide trusted local checkouts. No network access or changes to study results.
"""
from argparse import ArgumentParser
import gzip
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from axiom_gtc.discrimination import scores, CUDA_PLANS


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("nnps", "loop", "mag"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--full", action="store_true", help="rerun three seeded NNPS screens and both LOOP query studies")
    parser.add_argument("--plan", choices=("numpy", "batched", "cpu")+CUDA_PLANS, default="cpu")
    args = parser.parse_args()
    nnps, loop, mag = (p.resolve(strict=True) for p in (args.nnps, args.loop, args.mag))
    gtc = Path(__file__).resolve().parents[1]
    paths = [str(x) for x in (gtc/"src", nnps/"src", loop, mag)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths))
    subprocess.run([sys.executable, "scripts/audit_witness_search.py", "--gtc", args.plan]+(["--replay"] if args.full else []),
                   cwd=nnps, env=env, check=True, stdout=sys.stderr)
    def replay(root, script, expected):
        got = subprocess.run([sys.executable, "scripts/"+script, "--plan", args.plan],
                             cwd=root, env=env, check=True, stdout=subprocess.PIPE)
        src = (root/expected).read_bytes()
        if expected.endswith(".gz"):
            src = gzip.decompress(src)
        if json.loads(got.stdout) != json.loads(src):
            raise ArithmeticError("different results from "+script)

    replay(nnps, "bench_witness_policy.py", "results/witness_search/policy.json")
    if args.full:
        for name in ("query_transfer", "query_support"):
            replay(loop, "bench_"+name+".py", "runs/investigation/"+name+".json.gz")
    sys.path[:0] = paths
    from omega.phase_design import run as phase
    from omega.phase_policy import generate, verify
    spec = importlib.util.spec_from_file_location("query_study", loop/"scripts/bench_active_queries.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls = []

    def backend(x, d):
        calls.append((len(x), len(x[0])))
        return scores(x, d, plan=args.plan)

    result = phase(backend)
    saved = json.loads((mag/"omega/phase_design_results.json").read_text())
    for key in ("predictions", "scenarios", "channels", "states", "controls", "scale", "physical_success"):
        if json.loads(json.dumps(result[key])) != saved[key]:
            raise ArithmeticError("MAG-GRAV replay differs for "+key)
    policy = generate(args.plan)
    if policy != json.loads((mag/"omega/phase_policy.json").read_text()):
        raise ArithmeticError("MAG-GRAV policy changed")
    checked = verify(policy)
    mag_calls = len(calls)
    trial = mod.run(backend)
    expected = json.loads((loop/"runs/investigation/active_queries.json").read_text())
    for k in ("results", "train_tasks", "test_tasks", "dsl_sha256", "queryable_indices", "distinct_sources"):
        if trial[k] != expected[k]:
            raise ArithmeticError("AXIOM-LOOP replay differs for "+k)
    print(json.dumps(dict(plan=args.plan, full=args.full, phase_policy=checked, nnps_audit="passed", phase_scenarios=len(result["scenarios"]),
                          phase_calls=mag_calls, query_calls=len(calls)-mag_calls,
                          query_tasks=trial["test_tasks"], query_hits=trial["results"]["minimax"]["correct"])))


if __name__ == "__main__":
    main()
