"""Independent forward-state and raw-output audit for the R36 receipts."""
import hashlib
import json
from pathlib import Path
import math
import sys

from r36_amplify import family, frozen_panel, ROOT


def forward_counts(fam):
    """Use columns and forward paths, not the production backward row table."""
    state=tuple(1<<i for i in range(fam.wires))
    layer={state:(1,1)}
    states=1
    for weights in fam.weights:
        nxt={}
        for columns,(count,mass) in layer.items():
            for (control,target),weight in zip(fam.gates,weights):
                out=tuple(v ^ (((v>>control)&1)<<target) for v in columns)
                c,m=nxt.get(out,(0,0));nxt[out]=(c+count,m+weight*mass)
        states+=len(nxt)
        layer=nxt
    target=tuple(sum(((r>>col)&1)<<row for row,r in enumerate(fam.target)) for col in range(fam.wires))
    return layer.get(target,(0,0)),states


def verify_case_identity(row,f):
    if (row["wires"],row["length"],row["candidates"])!=(f.wires,f.length,f.candidates):
        raise ValueError("case shape mismatch")
    if tuple(map(tuple,row["gates"]))!=f.gates or tuple(map(tuple,row["weights"]))!=f.weights or tuple(row["target"])!=f.target:
        raise ValueError("case oracle identity mismatch")
    (count,mass),states=forward_counts(f)
    if row["marked"]!=count:
        raise ValueError("independent exact count mismatch")
    num,den=row.get("probability",row.get("p"))
    if den<=0 or num*f.denominator!=mass*den:
        raise ValueError("independent weighted mass mismatch")
    return states


def verify_trial(f,trial,budget=None):
    q,c=trial["quantum"],trial["classical"]
    if q["phase_queries"]!=sum(q["rounds"]) or q["checks"]!=len(q["rounds"]):
        raise ValueError("query accounting mismatch")
    total=q["phase_queries"]+q["checks"]
    if budget is None: budget=total
    if not 0<=total<=budget or not 1<=c["queries"]<=budget:
        raise ValueError("query budget exceeded")
    for result in (q,c):
        if result["success"]:
            if result["word"] is None or not f.verify(tuple(result["word"])):
                raise ValueError("incorrect successful witness")
        elif result["word"] is not None:
            raise ValueError("failed trial contains claimed witness")


def audit(primary,fixed):
    source=hashlib.sha256((ROOT/"src/axiom_gtc/amplitude_amplify_r36.py").read_bytes()).hexdigest()
    for data,protocol in ((primary["scope"],"R36_AMPLIFY_PROTOCOL.md"),(fixed,"R36_AMPLIFY_FIXED_BUDGET_PROTOCOL.md")):
        if data["implementation_sha256"]!=source or data["protocol_sha256"]!=hashlib.sha256((ROOT/"docs"/protocol).read_bytes()).hexdigest():
            raise ValueError("source/protocol hash mismatch")
    cases=list(frozen_panel())+[(family(3,12,36101,True),36101),(family(4,8,36102,True),36102)]
    if len(primary["cases"])!=len(cases):
        raise ValueError("primary panel incomplete")
    ntrials=0;states=[]
    for i,((f,seed),row) in enumerate(zip(cases,primary["cases"]),1):
        if (row["case"],row["seed"])!=(i,seed): raise ValueError("case index mismatch")
        states.append(verify_case_identity(row,f))
        if row["marked"]:
            if not f.verify(tuple(row["structured_classical"]["word"])):
                raise ValueError("bad structured direct witness")
        if "unmarked_control" in row and f.verify(tuple(row["unmarked_control"]["word"])):
            raise ValueError("bad negative control")
        if "max_coordinate_error" in row and (not 0<=row["max_coordinate_error"]<=1e-10 or not 0<=row["max_probability_error"]<=1e-10):
            raise ValueError("amplitude tolerance exceeded")
        if "trials" in row:
            if len(row["trials"])!=24: raise ValueError("missing primary trials")
            for t,trial in enumerate(row["trials"]):
                if trial["seed"]!=37000+100*i+t: raise ValueError("trial seed mismatch")
                verify_trial(f,trial);ntrials+=1
            if row["quantum_success"]!=sum(t["quantum"]["success"] for t in row["trials"]) or row["classical_success"]!=sum(t["classical"]["success"] for t in row["trials"]):
                raise ValueError("primary aggregate mismatch")
        if "scaled_unknown_search" in row:
            q=row["scaled_unknown_search"]
            if q["success"] and not f.verify(tuple(q["word"])):
                raise ValueError("scale witness mismatch")
    if len(fixed["cases"])!=12: raise ValueError("fixed panel incomplete")
    totals={str(b):{k:0 for k in ("quantum_success","classical_success")} for b in (16,64,256)}
    for i,row in enumerate(fixed["cases"],1):
        seed=38000+i
        if (row["case"],row["seed"])!=(i,seed): raise ValueError("fixed case index mismatch")
        w,l,skew=(3,4,False) if i<=4 else (3,6,True) if i<=8 else (4,4,bool(seed%2))
        f=family(w,l,seed,skew)
        states.append(verify_case_identity(row,f))
        if not f.verify(tuple(row["direct_classical_witness"])): raise ValueError("fixed direct witness mismatch")
        if not 0<=row["max_coordinate_error"]<=1e-10: raise ValueError("fixed amplitude tolerance exceeded")
        for j,b in enumerate((16,64,256)):
            block=row["budgets"][str(b)]
            if len(block["trials"])!=24: raise ValueError("missing fixed-budget trials")
            for t,trial in enumerate(block["trials"]):
                if trial["seed"]!=39000+1000*j+100*i+t: raise ValueError("fixed seed mismatch")
                verify_trial(f,trial,b);ntrials+=1
            for k,arm in (("quantum_success","quantum"),("classical_success","classical")):
                if block[k]!=sum(t[arm]["success"] for t in block["trials"]): raise ValueError("fixed aggregate mismatch")
                totals[str(b)][k]+=block[k]
    if totals!=fixed["totals"]: raise ValueError("total mismatch")
    return {"independent_forward_count_cases":len(states),"raw_success_and_query_audited_trials":ntrials,
            "forward_state_counts":states,"fixed_budget_totals":totals}


if __name__=="__main__":
    root=ROOT/"docs/evidence/r36-amplify"
    p=json.loads((root/"receipt.json").read_text())
    f=json.loads((root/"fixed_budget.json").read_text())
    result=audit(p,f)
    # Negative controls for resealed numerical count, raw witness, and budget.
    cases=[(p["cases"][0],p["cases"][0]["marked"]+1),
           (f["cases"][0],f["cases"][0]["marked"]+1)]
    for row,bad in cases:
        original=row["marked"];row["marked"]=bad
        try: audit(p,f)
        except ValueError: pass
        else: raise AssertionError("tampered count accepted")
        row["marked"]=original
    t=p["cases"][0]["trials"][0]["quantum"]
    original=t["word"];t["word"]=[-1]*len(original)
    try: audit(p,f)
    except ValueError: pass
    else: raise AssertionError("tampered witness accepted")
    t["word"]=original
    t["phase_queries"]+=1
    try: audit(p,f)
    except ValueError: pass
    else: raise AssertionError("tampered counter accepted")
    t["phase_queries"]-=1
    result["negative_controls_rejected"]=4
    (root/"independent_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
