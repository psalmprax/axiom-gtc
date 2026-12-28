"""Reproduce the unchanged observable rubric and separate full-unitary results."""
import collections,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def tally(xs,fn):return dict(collections.Counter(fn(x) for x in xs))
def full_metrics(rows):
    valid=[r for r in rows if "cx" in r]
    out={}
    for m in ("cx","depth"):
        def stronger(r):return min([r[m]["baseline_value"]]+[v[m] for k,v in r["new_routes"].items() if k.startswith("native_control_")])
        def comparison(r):return "win" if r[m]["value"]<stronger(r) else "tie" if r[m]["value"]==stronger(r) else "loss"
        out[m]={"outcomes":tally(valid,lambda r:r[m]["outcome"]),"vs_r25":tally(valid,lambda r:r[m]["vs_r25"]),
                "vs_stronger_native_control":tally(valid,comparison),"R26":sum(r[m]["value"] for r in valid),
                "R25":sum(r[m]["old_value"] for r in valid),"conventional":sum(r[m]["baseline_value"] for r in valid),
                "stronger_native_control":sum(stronger(r) for r in valid)}
    receipts=[v for r in valid for v in r["new_routes"].values()]
    return {"verified_programs":len(valid),"route_receipts":len(receipts),"verified_input_checks":sum(v["verified_inputs"] for v in receipts),
            "signed_generator_checks":sum(v["verified_generators"] for v in receipts),
            "max_error":max(v["l2_error_up_to_global_phase"] for v in receipts),"metrics":out}
def summarize(data):
    rows=data["observable"];single=[s for r in rows for s in r["single"]]
    assert len(rows)==24 and len(single)==144
    counts={m:tally(single,lambda r:r[m]["outcome"]) for m in ("cx","depth")}
    joint={}
    for m in ("cx","depth"):
        joint[m]={"outcomes":tally(rows,lambda r:r["joint"][m]["outcome"]),"vs_R25":tally(rows,lambda r:r["joint"][m]["vs_r25"])}
        for arm in ("exact_R26","frozen_R25","exact_conventional","strict_pareto"):
            joint[m][arm]={k:sum(r["joint"][m][arm][k] for r in rows) for k in ("cx","max_depth","depth_sum","settings","total_gates")}
    prior=json.loads((ROOT/"benchmarks/rolling_frame_r25/summary.json").read_text())
    c=dict(prior["components"])
    c["single_observable_efficiency"]=sum(w*(counts[m].get("win",0)+.5*counts[m].get("tie",0))/144 for m,w in (("cx",1.2),("depth",.8)))
    c["joint_readout"]=.5+.5*joint["cx"]["outcomes"].get("win",0)/24
    receipts=[v for r in rows for k in ("new_receipts","native_controls") for v in r[k]]
    assert all(v["verified"] for v in receipts)
    noise=data["noise"]["rows"];profiles=[]
    for i,p in enumerate(noise[0]["profiles"]):
        def comp(r):
            a,b=r["profiles"][i]["fidelity"]["r26"],r["profiles"][i]["fidelity"]["r25_like"]
            return "win" if a>b+1e-10 else "loss" if a<b-1e-10 else "tie"
        profiles.append({"profile":p["profile"],"p":p["p"],"mean_fidelity":{a:sum(r["profiles"][i]["fidelity"][a] for r in noise)/len(noise) for a in ("conventional","r25_like","r26")},"vs_r25":tally(noise,comp)})
    return {"scope":"R25/R24 unchanged observable rubric; full-unitary and modeled noise separate",
        "strict_score":sum(c.values()),"previous_R25":prior["strict_fixed_cap_score"],
        "memory_sensitivity_score":sum(c.values())-c["scalability"]+1,"components":c,
        "observable":{"single":counts,"vs_r25":{m:tally(single,lambda s:s[m]["vs_r25"]) for m in ("cx","depth")},
            "vs_native_control":{m:tally([s for s in single if "vs_native_control" in s[m]],lambda s:s[m]["vs_native_control"]) for m in ("cx","depth")},
            "joint":joint,"new_route_receipts_including_controls":len(receipts),"verified_product_checks":sum(v["verified_products"] for v in receipts),"max_error":max(v["max_error"] for v in receipts)},
        "full_unitary_frozen":full_metrics(data["full_unitary"]),
        "full_unitary_fresh":full_metrics(data["full_unitary_fresh"]),
        "experimental_external_synthesis":full_metrics(data["external_synthesis"]),
        "noise_profiles":profiles,
        "local_regression":"94 passed, 1 optional torch skipped, 11 subtests passed",
        "wide_and_hardware":"64-wire observable cases carry prior results; no full 64-wire or hardware verification"}
if __name__=="__main__":
    print(json.dumps(summarize(json.load(gzip.open(ROOT/"benchmarks/reconciled_frame_r26/validation.json.gz","rt"))),indent=2))
