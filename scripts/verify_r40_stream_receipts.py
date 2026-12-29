"""Reconcile strict-cap receipts with same-configured-cap and independent references."""
import argparse,json,statistics
from pathlib import Path
def load(root,name):return json.loads((root/name).read_text())["rows"]
def stat(x):return dict(matched=len(x),wins=sum(v>1 for v in x),median=statistics.median(x) if x else None)
def frozen_refs(root):
    out={}
    for name in ("r38_pauli_flow_receipt.json","r38_pauli_flow_holdout_receipt.json",
                 "r39_shared_flow_new_receipt.json","r39_shared_flow_holdout_reference_receipt.json"):
        for r in load(root,name):
            out.setdefault(r["seed"],{}).update({k:v for k,v in r["routes"].items() if (k.startswith("aer") or k=="gate") and "values" in v})
    for name,k in (("r38_tree_tensor_reference_receipt.json","tree"),("r38_gate_tensor_reference_receipt.json","gate")):
        for r in load(root,name):
            if r.get("rows"):out.setdefault(r["seed"],{})[k]={**r,"values":[v.get("value") for v in r["rows"]]}
    return out
def compare(root,panel,budget_name):
    path=root/f"r40_stream_{panel}_{budget_name}.json";d=json.loads(path.read_text());rows=d["rows"];budget=d["budget"]
    refs=frozen_refs(root) if panel=="frozen" else {r["seed"]:r["routes"] for r in load(root,f"r40_stream_{panel}_reference.json")}
    if panel=="new" and (root/"r40_stream_new_reference_retry.json").exists():
        for r in load(root,"r40_stream_new_reference_retry.json"):refs.setdefault(r["seed"],{}).update(r["routes"])
    expected=(list(range(38000,38012))+list(range(38100,38106))+list(range(38200,38206))+
              list(range(39000,39012))+list(range(39100,39106))) if panel=="frozen" else list(range(40000,40012)) if panel=="new" else list(range(40100,40106))
    assert [r["seed"] for r in rows]==expected
    assert all(set(r["routes"])=={"r38","r39","r40"} for r in rows),path
    result={};errors=[];external_err=[];external_rat=[];own_width=0.;details=[];caps=0
    for route in ("r38","r39","r40"):
        vals=[r["routes"][route] for r in rows];rss=[v["rss_kib"] for v in vals if "rss_kib" in v]
        result[route]=dict(admitted=sum(v.get("admitted",0) or 0 for v in vals),complete=sum(v["status"]=="ok" for v in vals),
            timeouts=sum(v["status"]=="timeout" for v in vals),failures=sum(v["status"]=="failure" for v in vals),
            max_logical_peak=max((v.get("peak_live_entries",0) for v in vals),default=0),
            median_rss_kib=statistics.median(rss) if rss else None,total_completed_seconds=sum(v.get("seconds",0) for v in vals),
            elapsed_coverage=sum("seconds" in v for v in vals))
    for row in rows:
        s=row["seed"];v=row["routes"]["r40"]
        if "peak_live_entries" in v:
            caps+=1
            assert v["peak_live_entries"]<=budget and v["peak_table_entries"]<=min(65536,budget),(s,budget,v)
            assert all(a.get("peak_live_entries",0)<=budget for a in v.get("attempts",[]))
        for k,r in row["routes"].items():
            if k=="r40":continue
            for a,b,interval in zip(v.get("values",()),r.get("values",()),v.get("intervals",())):
                if a is None or b is None:continue
                errors.append(abs(a-b));assert abs(a-b)<1e-8 and interval[0]-1e-8<=b<=interval[1]+1e-8,(s,k,a,b)
        ext=refs.get(s,{})
        for k,r in ext.items():
            for a,b,interval in zip(v.get("values",()),r.get("values",()),v.get("intervals",())):
                if a is None or b is None:continue
                external_err.append(abs(a-b));assert abs(a-b)<1e-8 and interval[0]-1e-8<=b<=interval[1]+1e-8,(s,k,a,b)
        completed={k:r for k,r in ext.items() if r.get("status")=="ok"}
        if v["status"]=="ok" and completed:external_rat.append(min(r["seconds"] for r in completed.values())/v["seconds"])
        own_width=max(own_width,max((i[1]-i[0] for i in v.get("intervals",()) if i is not None),default=0.))
        details.append(dict(seed=s,status=v["status"],admitted=v.get("admitted"),peak=v.get("peak_live_entries"),rss_kib=v.get("rss_kib"),
            modes=[a.get("mode") for a in v.get("attempts",[]) if a.get("mode")],max_slices=max((a.get("slices",1) for a in v.get("attempts",[])),default=1)))
    compared={}
    for route in ("r38","r39"):
        full=[(r["routes"][route],r["routes"]["r40"]) for r in rows if r["routes"][route]["status"]==r["routes"]["r40"]["status"]=="ok"]
        added=lost=0
        for row in rows:
            a=row["routes"][route];b=row["routes"]["r40"]
            for x,y in zip(a.get("values",()),b.get("values",())):
                added+=x is None and y is not None;lost+=x is not None and y is None
        compared[route]=dict(time=stat([a["seconds"]/b["seconds"] for a,b in full]),
            logical_peak=stat([a["peak_live_entries"]/max(1,b["peak_live_entries"]) for a,b in full]),
            rss=stat([a["rss_kib"]/b["rss_kib"] for a,b in full]),new_admissions_on_observed_pairs=added,lost_admissions_on_observed_pairs=lost)
    return dict(cases=len(rows),queries=sum(r["queries"] for r in rows),budget=budget,cap_certified_cases=caps,routes=result,compared=compared,
        same_budget_comparisons=len(errors),same_budget_max_error=max(errors,default=0.),
        external_comparisons=len(external_err),external_max_error=max(external_err,default=0.),
        max_own_interval_width=own_width,external_time=stat(external_rat),details=details)

def ladder(root):
    rows=load(root,"r40_stream_budget_ladder.json")
    old={r["seed"]:r["routes"]["r39b"] for name in ("r39_shared_flow_b_frozen_receipt.json","r39_shared_flow_b_new_receipt.json") for r in load(root,name)}
    assert len(rows)==12
    errors=[]
    for r in rows:
        assert r["peak"]<=r["budget"]
        for a,b in zip(r["values"],old[r["seed"]]["values"]):
            if a is None or b is None:continue
            errors.append(abs(a-b));assert abs(a-b)<1e-8
    return dict(cases=len(rows),queries=sum(r["queries"] for r in rows),admitted=sum(r["admitted"] for r in rows),
                comparisons=len(errors),max_error=max(errors,default=0.))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("benchmarks"));p.add_argument("--out",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args()
    pairs=[("frozen",x) for x in ("tight","moderate","loose")]+[("new",x) for x in ("tight","moderate")]+[("holdout","tight")]
    result={}
    for panel,budget in pairs:
        if a.partial:
            path=a.root/f"r40_stream_{panel}_{budget}.json"
            if not path.exists():continue
            rows=json.loads(path.read_text())["rows"]
            if any(set(r["routes"])!={"r38","r39","r40"} for r in rows):continue
            if panel!="frozen" and not (a.root/f"r40_stream_{panel}_reference.json").exists():continue
        result[f"{panel}_{budget}"]=compare(a.root,panel,budget)
    if not a.partial or len(load(a.root,"r40_stream_budget_ladder.json"))==12:result["ladder"]=ladder(a.root)
    data=json.dumps(result,indent=2)+"\n"
    if a.out:a.out.write_text(data)
    else:print(data)
