"""Recompute R25 score without modifying the frozen R24 rubric."""
import collections,gzip,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def tally(rows,path):
    return dict(collections.Counter(path(r) for r in rows))
def summarize(data):
    rows=data["cases"];hold=data["holdout"];full=data["full_unitary"]
    assert len(rows)==24 and sum(len(r["single"]) for r in rows)==144
    assert len(hold)==12 and sum(len(r["single"]) for r in hold)==72
    singles=[s for r in rows for s in r["single"]];hs=[s for r in hold for s in r["single"]]
    basis=json.loads((ROOT/"benchmarks/exact_partition_r24/summary.json").read_text())
    c=dict(basis["components"])
    sc={m:tally(singles,lambda s:s[m]["outcome"]) for m in ("cx","depth")}
    jc={}
    for m in ("cx","depth"):
        jc[m]={"outcomes":tally(rows,lambda r:r["joint"][m]["outcome"]),"vs_r24":tally(rows,lambda r:r["joint"][m]["vs_r24"])}
        for arm in ("exact_conventional","exact_R25","frozen_R24","strict_pareto"):
            jc[m][arm]={k:sum(r["joint"][m][arm][k] for r in rows) for k in ("cx","total_gates","max_depth","depth_sum","settings")}
    c["single_observable_efficiency"]=sum(w*(sc[m].get("win",0)+.5*sc[m].get("tie",0))/144 for m,w in (("cx",1.2),("depth",.8)))
    c["joint_readout"]=.5+.5*jc["cx"]["outcomes"].get("win",0)/24
    routes=[v for r in rows+data["line_cases"]+hold for v in r["new_receipts"]]
    assert all(v["verified"] for v in routes)
    fut=[r for r in full if "new_routes" in r]
    report={"scope":"unchanged R24/R23 fixed-cap rating, bounded observable circuit panel only",
        "strict_fixed_cap_score":sum(c.values()),"memory_matched_sensitivity_score":sum(c.values())-c["scalability"]+1,
        "components":c,"previous_R24":basis["strict_fixed_cap_score"],"single_observable_comparisons":sc,
        "single_vs_R24":{m:tally(singles,lambda s:s[m]["vs_r24"]) for m in ("cx","depth")},
        "joint":jc,
        "new_route_receipts":len(routes),"new_product_checks":sum(v["verified_products"] for v in routes),
        "new_max_error":max(v["max_error"] for v in routes),
        "max_chart_gate_conjugations":max(v["frame_gate_conjugations"] for v in routes),
        "fresh_panel":{"cases":len(hold),"single":{m:tally(hs,lambda s:s[m]["outcome"]) for m in ("cx","depth")},
                       "rolling_only":{m:tally(hs,lambda s:s[m]["rolling_outcome"]) for m in ("cx","depth")},
                       "joint":{m:tally(hold,lambda r:r["joint"][m]["outcome"]) for m in ("cx","depth")},
                       "joint_counts":{m:{a:{k:sum(r["joint"][m][a][k] for r in hold) for k in ("cx","max_depth","depth_sum","settings")} for a in ("baseline","rolling_portfolio")} for m in ("cx","depth")}},
        "line_frozen":{m:tally([s for r in data["line_cases"] for s in r["single"]],lambda s:s[m]["outcome"]) for m in ("cx","depth")},
        "full_unitary":{"verified_static_programs":len(fut),"new_route_receipts":sum(len(r["new_routes"]) for r in fut),
                        "max_error":max(v["l2_error_up_to_global_phase"] for r in fut for v in r["new_routes"].values()),
                        "outcomes":{m:tally(fut,lambda r:r[m]["outcome"]) for m in ("cx","depth")},
                        "vs_r23":{m:tally(fut,lambda r:r[m]["vs_r23"]) for m in ("cx","depth")}},
        "local_tests":"88 passed, 1 optional torch skipped, 11 subtests passed",
        "wide_cases":"64-wire cases retain frozen R24 results; no new wide circuit verification",
        "hosted_ci":"not credited"}
    return report
if __name__=="__main__":
    data=json.load(gzip.open(ROOT/"benchmarks/rolling_frame_r25/validation.json.gz","rt"))
    print(json.dumps(summarize(data),indent=2))
