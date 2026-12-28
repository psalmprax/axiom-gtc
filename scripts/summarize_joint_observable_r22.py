"""Reproduce the predeclared R22 rubric from the complete verified panel."""
import argparse,collections,json,gzip
from pathlib import Path

def summarize(data,local_passed=True,hosted_ci=False):
    cases=data["cases"];line=data["line_cases"]
    if len(cases)!=24 or len(line)!=2:raise ValueError("incomplete full panel")
    all_routes=[d for c in cases+line for d in c["all_routes"]]
    all_products=sum(d["verified_products"] for d in all_routes)
    protected=sum(d["verified_products"] for d in all_routes if d["verified"])
    singles={obj:dict(collections.Counter(s[obj]["outcome"] for c in cases for s in c["single"])) for obj in ("cx","depth")}
    line_singles={obj:dict(collections.Counter(s[obj]["outcome"] for c in line for s in c["single"])) for obj in ("cx","depth")}
    families=sorted({c["family"] for c in cases})
    certs=[v for c in cases for v in c["certified_observables"]]
    hard=[v for c in cases if c["family"] in ("hardware_ansatz","dense_noncommuting") for v in c["certified_observables"]]
    joint={}
    for obj in ("cx","depth"):
        metric="cx" if obj=="cx" else "max_depth"
        j=[c["joint"][obj] for c in cases]
        joint[obj]={}
        for name in ("conventional","r21_repeated","r22_joint_portfolio","r22_matched_settings","r22_strict_pareto"):
            metrics=[row[name] for row in j];base=[row["conventional"] for row in j]
            outcomes=collections.Counter("win" if a[metric]<b[metric] else "loss" if a[metric]>b[metric] else "tie" for a,b in zip(metrics,base))
            joint[obj][name]={"outcomes":dict(outcomes),**{key:sum(v[key] for v in metrics) for key in ("cx","total_gates","max_depth","depth_sum","settings")}}
    def win_value(c):
        return (c.get("win",0)+.5*c.get("tie",0))/sum(c.values())
    score={
      "correctness":2*protected/all_products,
      "single_observable_efficiency":1.2*win_value(singles["cx"])+.8*win_value(singles["depth"]),
      "breadth":1.5*len(families)/(len(families)+2),
      "joint_readout":.5*(protected==all_products)+.5*joint["cx"]["r22_matched_settings"]["outcomes"].get("win",0)/len(cases),
      "scalability":.5*all(d["verified"] for c in cases if c["input_wires"]==64 for d in c["all_routes"])+.5*sum(v["admitted"] for v in hard)/len(hard),
      "certified_robustness":sum(v["verified"] for v in certs)/len(certs),
      "reproducibility_and_ci":.5*local_passed+.25*hosted_ci,
      "routing_and_physical_validation":.25*all(d["verified"] for c in line for d in c["all_routes"])
    }
    return {"scope":"implementation rating for R22 observable compiler; excludes unsupported arbitrary full-state equality and physical quantum superiority",
            "programs":len(cases),"line_programs":len(line),"algorithm_families":families,"route_group_records":len(all_routes),
            "verified_product_expectations":protected,"product_expectations_total":all_products,
            "maximum_route_error":max(d["max_error"] for d in all_routes),
            "single_observable_comparisons":singles,"line_single_comparisons":line_singles,"joint":joint,
            "certified_observables":{"admitted":sum(v["admitted"] for v in certs),"attempted":len(certs),
            "hard_admitted":sum(v["admitted"] for v in hard),"hard_attempted":len(hard)},
            "score_components":score,"R22_score":sum(score.values()),
            "R21_raw_score_without_joint_credit":sum(score.values())-score["joint_readout"],
            "local_passed":local_passed,"hosted_ci_passed":hosted_ci}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("validation",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--local-passed",action="store_true");p.add_argument("--hosted-ci-passed",action="store_true")
    a=p.parse_args()
    raw=gzip.open(a.validation,"rt").read() if a.validation.suffix==".gz" else a.validation.read_text()
    summary=summarize(json.loads(raw),a.local_passed,a.hosted_ci_passed)
    a.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))
