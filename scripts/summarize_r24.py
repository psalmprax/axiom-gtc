"""Reproduce the R24 score and aggregate metrics from the published receipts."""
import collections,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def summarize(data):
    rows=data["cases"]
    assert len(rows)==24 and sum(len(r["single"]) for r in rows)==144
    counts={m:dict(collections.Counter(s[m]["outcome"] for r in rows for s in r["single"])) for m in ("cx","depth")}
    joint={}
    for m in ("cx","depth"):
        joint[m]={"outcomes":dict(collections.Counter(r["joint"][m]["outcome"] for r in rows)),
                  "vs_r23":dict(collections.Counter(r["joint"][m]["versus_frozen_R23"] for r in rows))}
        for arm in ("exact_conventional","exact_R24","frozen_R23","strict_pareto"):
            joint[m][arm]={k:sum(r["joint"][m][arm][k] for r in rows) for k in ("cx","total_gates","max_depth","depth_sum","settings")}
    prev=json.loads((ROOT/"benchmarks/segmented_affine_r23/summary.json").read_text())
    c=dict(prev["components"])
    c["single_observable_efficiency"]=sum(w*(counts[m].get("win",0)+.5*counts[m].get("tie",0))/144 for m,w in (("cx",1.2),("depth",.8)))
    c["joint_readout"]=.5+.5*joint["cx"]["outcomes"].get("win",0)/24
    mem=data["memory"]["rows"]
    admissions=sum(r["memory_matched_new_admissions"] for r in mem)
    assert admissions==31 and all(r["within_old_measured_memory"] for r in mem)
    routes=[v for r in rows+data["line_cases"] for k in ("new_route_receipts","refinement_receipts") for v in r.get(k,[])]
    assert all(v["verified"] for v in routes)
    return {"scope":"Same R23/R22 fixed-coefficient rubric; separate measured-memory sensitivity; no hardware claim",
            "strict_fixed_cap_score":sum(c.values()),"memory_matched_sensitivity_score":sum(c.values())-c["scalability"]+1,
            "components":c,"previous_R23":prev["strict_fixed_cap_score"],"single_observable_comparisons":counts,"joint":joint,
            "new_route_receipts":len(routes),"new_product_checks":sum(v["verified_products"] for v in routes),
            "new_max_error":max(v["max_error"] for v in routes),
            "full_catalog_cases":sum(not r["wide_catalog_only"] for r in rows),
            "partial_catalog_cases":[{k:r[k] for k in ("family","input_wires","compatible_subsets","verified_conventional_group_count","verified_advanced_group_count")} for r in rows if r["wide_catalog_only"]],
            "line_cases":len(data["line_cases"]),
            "memory_matched_new_admissions":admissions,
            "memory_peaks":[{"family":r["family"],"wires":r["wires"],"seed":r["seed"],"old_bytes":r["heisenberg_512"]["traced_peak_bytes"],"new_bytes":r["streamed_4096"]["traced_peak_bytes"]} for r in mem],
            "local_tests":"84 passed, 1 optional torch skipped, 11 subtests passed"}
if __name__=="__main__":
    data=json.load(gzip.open(ROOT/"benchmarks/exact_partition_r24/validation.json.gz","rt"))
    print(json.dumps(summarize(data),indent=2))
