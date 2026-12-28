"""Meet-in-the-middle witness search for every primary R36 target."""
from itertools import product
from pathlib import Path
import hashlib
import json
import time
from r36_amplify import family, frozen_panel, storage_estimate, ROOT
from axiom_gtc.amplitude_amplify_r36 import identity, transition, circuit_rows


def first_mitm(fam):
    midpoint=fam.length//2
    radix=len(fam.gates)
    suffixes={}
    suffix_words=prefix_words=0
    start=time.perf_counter()
    for word in product(range(radix),repeat=fam.length-midpoint):
        state=fam.target
        for g in reversed(word):
            state=transition(state,fam.gates[g])
        suffixes.setdefault(state,word)
        suffix_words+=1
    witness=None
    for pre in product(range(radix),repeat=midpoint):
        prefix_words+=1
        state=circuit_rows(fam.wires,fam.gates,pre)
        if state in suffixes:
            witness=pre+suffixes[state]
            if not fam.verify(witness):
                raise AssertionError("incorrect joined witness")
            break
    return {"word":witness,"suffix_words":suffix_words,"prefix_words":prefix_words,
            "midpoints":len(suffixes),"seconds":time.perf_counter()-start,
            "estimated_table_bytes":storage_estimate(suffixes)}


if __name__=="__main__":
    root=ROOT/"docs/evidence/r36-amplify"
    original=json.loads((root/"receipt.json").read_text())
    cases=list(frozen_panel())+[(family(3,12,36101,True),36101),(family(4,8,36102,True),36102)]
    rows=[]
    for i,((fam,seed),old) in enumerate(zip(cases,original["cases"]),1):
        res=first_mitm(fam)
        assert bool(res["word"] is not None)==bool(old["marked"])
        rows.append({"case":i,"seed":seed,"mitm":res,"dp_total_seconds":old.get("structured_classical",{}).get("total_seconds"),
                     "lex_first_seconds":old.get("first_classical",{}).get("seconds")})
        print(i,res["suffix_words"],res["prefix_words"],res["seconds"],flush=True)
    total=sum(min(row["mitm"]["seconds"],row["dp_total_seconds"],row["lex_first_seconds"]) for row in rows[:12])
    data={"protocol_sha256":hashlib.sha256((ROOT/"docs/R36_AMPLIFY_MITM_PROTOCOL.md").read_bytes()).hexdigest(),
          "primary_receipt_sha256":hashlib.sha256((root/"receipt.json").read_bytes()).hexdigest(),
          "strongest_hindsight_classical_portfolio_seconds":total,"cases":rows}
    (root/"mitm.json").write_text(json.dumps(data,indent=2)+"\n")
    print("portfolio total",total,flush=True)
