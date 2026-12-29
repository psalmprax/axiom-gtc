"""Cross-check retained receipts with independent comparator values."""
import argparse,json,statistics
from pathlib import Path
def load(root,name):
    return json.loads((root/name).read_text())["rows"]
def stat(rows,route):
    vals=[r["routes"].get(route,{}) for r in rows]
    return dict(cases=len(rows),complete=sum(x.get("status")=="ok" for x in vals),
                admitted=sum(x.get("admitted",0) or 0 for x in vals),timeouts=sum(x.get("status")=="timeout" for x in vals))
def check(root):
    base=load(root,"r38_pauli_flow_receipt.json");hold=load(root,"r38_pauli_flow_holdout_receipt.json")
    b=load(root,"r38_pauli_flow_refined_receipt.json");c=load(root,"r38_pauli_flow_portfolio_receipt.json")
    ch=load(root,"r38_pauli_flow_portfolio_holdout_receipt.json");cf=load(root,"r38_pauli_flow_portfolio_fresh_receipt.json")
    tree={r["seed"]:r for r in load(root,"r38_tree_tensor_reference_receipt.json")}
    gate={r["seed"]:r for r in load(root,"r38_gate_tensor_reference_receipt.json")}
    assert set(tree)==set(range(38000,38006))|set(range(38100,38106))|set(range(38200,38206))
    assert set(gate)==set(range(38000,38012))|set(range(38100,38106))
    assert [r["seed"] for r in c]==list(range(38000,38012))
    assert [r["seed"] for r in ch]==list(range(38100,38106))
    assert [r["seed"] for r in cf]==list(range(38200,38206))
    def compare(rows,route,previous):
        old={r["seed"]:r["routes"] for r in previous};cases=[];ratios=[];tree_ratios=[];old_ratios=[];errors=[];matched=0;widest=0
        for row in rows:
            seed=row["seed"];a=row["routes"][route];b=old.get(seed,{})
            refs={k:v for k,v in b.items() if k.startswith("aer") and v.get("status")=="ok"}
            for k,rec in (("tree",tree.get(seed,{})),("gate",gate.get(seed,{}))):
                if rec.get("rows"):
                    refs[k]={**rec,"values":[r.get("value") for r in rec["rows"]]}
            err=[];comps=0
            for ref in refs.values():
                for x,y,interval in zip(a.get("values",()),ref["values"],a.get("intervals",())):
                    if x is None or y is None:continue
                    comps+=1;err.append(abs(x-y));assert abs(x-y)<=1e-8,(seed,x,y)
                    assert interval[0]-1e-8<=y<=interval[1]+1e-8,(seed,x,y,interval)
            errs=max(err,default=0.);errors.extend(err);matched+=comps
            widest=max(widest,max((h-l for interval in a.get("intervals",[]) if interval is not None for l,h in [interval]),default=0.))
            full={k:v for k,v in refs.items() if v["status"]=="ok"}
            best=None;ratio=None
            if a["status"]=="ok" and full:
                best=min(full,key=lambda k:full[k]["seconds"]);ratio=full[best]["seconds"]/a["seconds"];ratios.append(ratio)
            if a["status"]=="ok" and "tree" in full:tree_ratios.append(full["tree"]["seconds"]/a["seconds"])
            if a["status"]=="ok" and b.get("r37",{}).get("status")=="ok":old_ratios.append(b["r37"]["seconds"]/a["seconds"])
            cases.append(dict(seed=seed,status=a["status"],admitted=a.get("admitted"),seconds=a.get("seconds"),
                              best_external=best,ratio=ratio,matched_values=comps,max_error=errs,max_table=a.get("max_table"),max_live=a.get("max_live")))
        def summarize(x):return dict(matched=len(x),wins=sum(v>1 for v in x),median=statistics.median(x) if x else None)
        return dict(**stat(rows,route),matched_reference_comparisons=matched,max_external_error=max(errors,default=0.),
                    widest_interval=widest,fastest_external=summarize(ratios),tree_reference=summarize(tree_ratios),r37=summarize(old_ratios),cases_detail=cases)
    return dict(first_baselines={k:stat(base,k) for k in ("flow","r37")},
                first_refined=compare(b,"refined",base),first_portfolio=compare(c,"portfolio",base),
                holdout_baselines={k:stat(hold,k) for k in ("flow","refined","r37")},
                holdout_portfolio=compare(ch,"portfolio",hold),fresh_portfolio=compare(cf,"portfolio",[]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("benchmarks"));p.add_argument("--out",type=Path);a=p.parse_args()
    result=check(a.root);data=json.dumps(result,indent=2)+"\n"
    if a.out:a.out.write_text(data)
    else:print(data)
