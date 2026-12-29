"""Reconcile R39 admissions against R38 and all independent references."""
import argparse,json,statistics
from pathlib import Path
def load(root,name):return json.loads((root/name).read_text())["rows"]
def old_refs(root):
    out={}
    for name in ("r38_pauli_flow_receipt.json","r38_pauli_flow_holdout_receipt.json"):
        for r in load(root,name):
            out.setdefault(r["seed"],{}).update({k:v for k,v in r["routes"].items() if k.startswith("aer") and v.get("status")=="ok"})
    for name,k in (("r38_tree_tensor_reference_receipt.json","tree"),("r38_gate_tensor_reference_receipt.json","gate")):
        for r in load(root,name):
            if r.get("rows"):out.setdefault(r["seed"],{})[k]={**r,"values":[v.get("value") for v in r["rows"]]}
    return out
def stats(v):return dict(matched=len(v),wins=sum(x>1 for x in v),median=statistics.median(v) if v else None)
def compare(root,panel):
    base=load(root,f"r39_shared_flow_{panel}_receipt.json")
    refined=base if panel=="holdout" else load(root,f"r39_shared_flow_b_{panel}_receipt.json")
    refs=old_refs(root) if panel=="frozen" else {}
    if panel=="new":
        refs={r["seed"]:{k:v for k,v in r["routes"].items() if (k.startswith("aer") or k=="gate") and "values" in v} for r in base}
    elif panel=="holdout":refs={r["seed"]:r["routes"] for r in load(root,"r39_shared_flow_holdout_reference_receipt.json")}
    expected=list(range(38000,38012))+list(range(38100,38106))+list(range(38200,38206)) if panel=="frozen" else list(range(39000,39012)) if panel=="new" else list(range(39100,39106))
    assert [r["seed"] for r in base]==expected and [r["seed"] for r in refined]==expected
    result={}
    for variant in ("r39","r39b"):
        actual={r["seed"]:r["routes"][variant] for r in (base if variant=="r39" else refined)}
        ratios=[];ext_ratios=[];detail=[];external_err=[];r38_err=[];max_width=0.;peak_ratios=[];products=unshared=peak=unshared_peak=0
        baseline_ad=ad=base_full=full=0;base_time=own_time=0.;ext_comps=old_comps=lost=0
        for row in base:
            s=row["seed"];x=row["routes"]["r38"];y=actual[s];baseline_ad+=x.get("admitted",0);ad+=y.get("admitted",0)
            base_full+=x.get("status")=="ok";full+=y.get("status")=="ok"
            assert "values" in x and "values" in y,(s,x["status"],y["status"])
            base_time+=x["seconds"];own_time+=y["seconds"]
            if x["status"]==y["status"]=="ok":ratios.append(x["seconds"]/y["seconds"])
            for a,b,v in zip(x["values"],y["values"],y["intervals"]):
                if a is not None and b is None:lost+=1
                if a is None or b is None:continue
                err=abs(a-b);r38_err.append(err);old_comps+=1
                assert err<1e-8 and v[0]-1e-8<=a<=v[1]+1e-8,(s,a,b,v)
            ext=refs.get(s,{})
            for k,ref in ext.items():
                for a,b,v in zip(y["values"],ref.get("values",()),y["intervals"]):
                    if a is None or b is None:continue
                    err=abs(a-b);external_err.append(err);ext_comps+=1
                    assert err<1e-8 and v[0]-1e-8<=b<=v[1]+1e-8,(s,k,a,b,v)
            completed={k:v for k,v in ext.items() if v["status"]=="ok"}
            best=None;ratio=None
            if y["status"]=="ok" and completed:
                best=min(completed,key=lambda k:completed[k]["seconds"]);ratio=completed[best]["seconds"]/y["seconds"];ext_ratios.append(ratio)
            max_width=max(max_width,max((v[1]-v[0] for v in y["intervals"] if v is not None),default=0))
            if x.get("peak_live_entries",0):peak_ratios.append(y["peak_live_entries"]/x["peak_live_entries"])
            for a in y["attempts"]:
                if a.get("independent_batch_products"):
                    products+=a["estimated_ring_products"];unshared+=a["independent_batch_products"]
                if a.get("independent_batch_peak_live"):
                    peak+=a["peak_live_entries"];unshared_peak+=a["independent_batch_peak_live"]
            detail.append(dict(seed=s,baseline_admitted=x["admitted"],admitted=y["admitted"],runtime_ratio=x["seconds"]/y["seconds"],
                fastest_external=best,external_ratio=ratio,peak_r38=x.get("peak_live_entries"),peak_new=y.get("peak_live_entries"),
                sliced_queries=sum(a.get("admitted",0) for a in y["attempts"] if a.get("slices"))))
        assert lost==0,(panel,variant,lost)
        result[variant]=dict(cases=len(base),queries=sum(r["queries"] for r in base),baseline_admitted=baseline_ad,admitted=ad,
            baseline_complete=base_full,complete=full,lost_baseline_queries=lost,r38_matched=stats(ratios),
            external_matched=stats(ext_ratios),r38_total_seconds=base_time,total_seconds=own_time,
            r38_comparisons=old_comps,r38_max_error=max(r38_err,default=0.),external_comparisons=ext_comps,
            external_max_error=max(external_err,default=0.),max_own_interval_width=max_width,
            query_partition_products=products,replicated_graph_products=unshared,
            query_partition_peak_sum=peak,replicated_graph_peak_sum=unshared_peak,
            median_ratio_to_sequential_r38_logical_peak=statistics.median(peak_ratios) if peak_ratios else None,detail=detail)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("benchmarks"));p.add_argument("--out",type=Path);a=p.parse_args()
    result={panel:compare(a.root,panel) for panel in ("frozen","new","holdout")}
    data=json.dumps(result,indent=2)+"\n"
    if a.out:a.out.write_text(data)
    else:print(data)
