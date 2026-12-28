"""Apply the unchanged R22 rubric to the frozen R22 workload panel."""
import argparse,collections,gzip,json
from pathlib import Path

def summarize(data,local_passed=False,hosted_ci=False):
    cases=data["cases"];line=data["line_cases"]
    if len(cases)!=24 or len(line)!=2:raise ValueError("incomplete panel")
    routes=[v for c in cases+line for v in c["new_routes"]]
    all_products=sum(v["verified_products"] for v in routes)
    verified=sum(v["verified_products"] for v in routes if v["verified"])
    singles={obj:dict(collections.Counter(s[obj]["outcome"] for c in cases for s in c["single"])) for obj in ("cx","depth")}
    breadth=len({c["family"] for c in cases})
    full=[r for r in data["full_unitary"]["rows"] if "routes" in r]
    full_checks=sum(v["verified_inputs"] for r in full for v in r["routes"].values())
    full_error=max(v["l2_error_up_to_global_phase"] for r in full for v in r["routes"].values())
    # Previously unsupported categories now tested within explicit bounds.
    dynamic=data["dynamic_affine_independent"]["dynamic"]
    dynamic_pass=bool(dynamic["checked_joint_moments"] and dynamic["resource_negative"]["reason"])
    full_pass=len(full)==22 and full_checks>0 and full_error<1e-7
    enc=data["encoded_noise"]
    enc_pass=(enc["candidate"]["cx"]<enc["baseline"]["cx"] and
              all(v["compact"]>v["conventional"] for r in enc["rows"] if r["p_cx_and_readout_bit_flip"]>0 for v in r["fidelities"]))
    state={}
    for cap in ("512","4096"):
        vals=[v for c in cases for v in c["state"]["union"][cap]]
        hard=[v for c in cases if c["family"] in ("dense_noncommuting","hardware_ansatz") for v in c["state"]["union"][cap]]
        dense=[v for c in cases if c["family"]=="dense_noncommuting" for v in c["state"]["union"][cap]]
        state[cap]={"admitted":sum(v["admitted"] for v in vals),"total":len(vals),"verified":sum(v["verified"] for v in vals),
                    "hard_admitted":sum(v["admitted"] for v in hard),"hard_total":len(hard),
                    "dense_admitted":sum(v["admitted"] for v in dense),"dense_total":len(dense)}
    joint={}
    for obj in ("cx","depth"):
        metric="cx" if obj=="cx" else "max_depth"
        j=[c["joint"][obj] for c in cases];joint[obj]={}
        for name in ("conventional","frozen_r22","r23_matched_settings","r23_strict_pareto"):
            metrics=[v[name] for v in j];base=[v["conventional"] for v in j]
            results=collections.Counter("win" if a[metric]<b[metric] else "loss" if a[metric]>b[metric] else "tie" for a,b in zip(metrics,base))
            joint[obj][name]={"outcomes":dict(results),**{k:sum(v[k] for v in metrics) for k in ("cx","total_gates","max_depth","depth_sum","settings")}}
        joint[obj]["versus_r22"]=dict(collections.Counter(c["joint"][obj]["versus_r22"] for c in cases))
    def win_value(c):return (c.get("win",0)+.5*c.get("tie",0))/sum(c.values())
    score={"correctness":2*verified/all_products,
           "single_observable_efficiency":1.2*win_value(singles["cx"])+.8*win_value(singles["depth"]),
           "breadth":1.5*(breadth+dynamic_pass+full_pass)/(breadth+2),
           "joint_readout":.5*(verified==all_products)+.5*joint["cx"]["r23_matched_settings"]["outcomes"].get("win",0)/len(cases),
           # Unchanged fixed 512 coefficient cap, not the larger reserve.
           "scalability":.5*all(v["verified"] for c in cases if c["input_wires"]==64 for v in c["new_routes"])+
                         .5*state["512"]["hard_admitted"]/state["512"]["hard_total"],
           "certified_robustness":state["512"]["verified"]/state["512"]["total"],
           "reproducibility_and_ci":.5*local_passed+.25*hosted_ci,
           # Small encoded noisy circuit experiment, not physical hardware.
           "routing_and_physical_validation":.25*all(v["verified"] for c in line for v in c["new_routes"])+.25*enc_pass}
    return {"scope":"same R22 rubric; bounded dynamic and full-unitary tasks newly supported; no physical hardware or universal claim",
            "strict_fixed_cap_score":sum(score.values()),"components":score,"frozen_R22_score":7.072222222222222,
            "single_observable_comparisons":singles,"joint":joint,"state_certification":state,
            "new_route_receipts":len(routes),"new_product_checks":all_products,"new_verified_products":verified,
            "new_max_error":max(v["max_error"] for v in routes),
            "full_unitary":{"verified_static_programs":len(full),"input_route_checks":full_checks,"max_error":full_error,
                            "cx":dict(collections.Counter(r["cx"]["outcome"] for r in full)),
                            "depth":dict(collections.Counter(r["depth"]["outcome"] for r in full))},
            "dynamic_verified":dynamic_pass,"full_unitary_verified":full_pass,"encoded_noise_improved":enc_pass,
            "dynamic_joint_moments":dynamic["checked_joint_moments"],
            "encoded_noise_means":enc["rows"],"local_passed":local_passed,"hosted_ci_passed":hosted_ci}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("validation",type=Path);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--local-passed",action="store_true");p.add_argument("--hosted-ci-passed",action="store_true")
    a=p.parse_args()
    raw=gzip.open(a.validation,"rt").read() if a.validation.suffix==".gz" else a.validation.read_text()
    summary=summarize(json.loads(raw),a.local_passed,a.hosted_ci_passed)
    a.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("R23",summary["strict_fixed_cap_score"],summary["components"])
