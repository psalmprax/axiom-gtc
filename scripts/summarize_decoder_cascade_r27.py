"""Reproduce the reported decoder trade-offs, verify held-out sample hashes."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/"docs/evidence/decoder-cascade-r27"
def binom_p(a,b):
    if not a+b:return 1.
    return min(1.,2*sum(math.comb(a+b,i) for i in range(min(a,b)+1))/2**(a+b))
def sum_held(rows,root):
    for r in rows:
        path=root/"samples"/r["sample_file"]
        with np.load(path,allow_pickle=False) as z:
            assert len(z["detectors"])==r["shots"] and hashlib.sha256(z["detectors"].tobytes()).hexdigest()==r["detector_sha256"] and hashlib.sha256(z["truth"].tobytes()).hexdigest()==r["truth_sha256"]
    out={"shots":sum(r["shots"] for r in rows),"modes":{},"paired":{}}
    for m in ("baseline","accurate","fast"):
        out["modes"][m]={k:sum(r["results"][m][k] for r in rows) for k in ("failures","invalid","decode_seconds","setup_seconds")}
    for m in ("accurate","fast"):
        a=sum(r["paired"][m]["rescued"] for r in rows);b=sum(r["paired"][m]["regressed"] for r in rows)
        out["paired"][m]={"rescued":a,"regressed":b,"descriptive_exact_p_two_sided":binom_p(a,b)}
    return out
def main(root):
    dev=[r for f in sorted(root.glob("dev-*.json")) for r in json.load(open(f))["rows"]]
    hold=[r for f in sorted(root.glob("heldout-*.json")) for r in json.load(open(f))["rows"]]
    high=[r for r in hold if r["rate"]==.005];low=[r for r in hold if r["rate"]==.002]
    assert len(dev)==6 and len(high)==6 and len(low)==2
    development={k:{"failures":sum(r["failures"][k] for r in dev),"simulated_path_time":sum(r["elapsed"][k] for r in dev)} for k in dev[0]["failures"]}
    out={"scope":"R27 fixed policies fresh matched Stim samples; no physical hardware or universal threshold claim",
         "development":{"shots":sum(r["shots"] for r in dev),"variants":development},
         "heldout_high":sum_held(high,root),"heldout_low":sum_held(low,root),
         "heldout_high_by_geometry":{k:sum_held([r for r in high if r["arm"]==k],root) for k in sorted({r["arm"] for r in high})}}
    geo=[r for f in sorted(root.glob("geometry-dev-*.json")) for r in json.load(open(f))["rows"]]
    geoh=[r for f in sorted(root.glob("geometry-heldout-*.json")) for r in json.load(open(f))["rows"]]
    def group(rows):
        return {k:{"failures":sum(r["failures"] for r in rows if r["arm"]==k),"shots":sum(r["shots"] for r in rows if r["arm"]==k)} for k in sorted({r["arm"] for r in rows})}
    out["geometry_development"]=group(geo);out["geometry_holdout"]=group(geoh)
    if (root/"cross3-distance.json").exists():out["cross3_fault_distance_audit"]=json.load(open(root/"cross3-distance.json"))
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);a=p.parse_args()
    print(json.dumps(main(a.root),indent=2))
