"""Supplemental held-out fixed-query budget comparison."""
from pathlib import Path
import json
import hashlib
import time
import platform
import numpy as np
from r36_amplify import family, timed, ROOT
from axiom_gtc.amplitude_amplify_r36 import (
    ExactOrbitTable, dense_amplify,dense_measure,orbit_amplify,
    unknown_fraction_search,classical_random,
)


def main():
    rows=[]
    for case,seed in enumerate(range(38001,38013),1):
        wires,length,skew=(3,4,False) if case<=4 else (3,6,True) if case<=8 else (4,4,bool(seed%2))
        f=family(wires,length,seed,skew)
        table,table_seconds=timed(ExactOrbitTable,f)
        (initial,mask),oracle_seconds=timed(f.dense_oracle)
        assert f.candidates==len(mask) and int(mask.sum())==table.count
        assert abs(float(np.sum(np.abs(initial[mask])**2))-float(table.probability))<1e-10
        max_error=max(float(np.max(np.abs(dense_amplify(initial,mask,k)-orbit_amplify(initial,mask,k))))
                      for k in (0,1,2,3,7,15))
        assert max_error<1e-10
        direct,direct_seconds=timed(table.sample,True,__import__("random").Random(seed))
        assert f.verify(direct)
        trials={}
        for budget_index,budget in enumerate((16,64,256)):
            results=[]
            start=time.perf_counter()
            for trial in range(24):
                trial_seed=39000+1000*budget_index+100*case+trial
                q=unknown_fraction_search(f,lambda k,r:dense_measure(initial,mask,k,f,r),trial_seed,query_budget=budget)
                c=classical_random(f,trial_seed,budget)
                assert q["phase_queries"]+q["checks"]<=budget and c["queries"]<=budget
                results.append({"seed":trial_seed,"quantum":q,"classical":c})
            trials[str(budget)]={"quantum_success":sum(r["quantum"]["success"] for r in results),
                                 "classical_success":sum(r["classical"]["success"] for r in results),
                                 "seconds":time.perf_counter()-start,"trials":results}
        rows.append({"case":case,"seed":seed,"wires":wires,"length":length,"candidates":f.candidates,
                     "gates":f.gates,"weights":f.weights,"target":f.target,
                     "marked":table.count,"p":[table.probability.numerator,table.probability.denominator],
                     "max_coordinate_error":max_error,"dense_oracle_seconds":oracle_seconds,
                     "dense_oracle_predicates":f.candidates,"table_seconds":table_seconds,
                     "table_states":table.states,"direct_classical_witness":direct,
                     "direct_sample_seconds":direct_seconds,"budgets":trials})
        print(case,[(b,x["quantum_success"],x["classical_success"]) for b,x in trials.items()],flush=True)
    totals={b:{k:sum(r["budgets"][b][k] for r in rows) for k in ("quantum_success","classical_success")}
            for b in ("16","64","256")}
    result={"protocol_sha256":hashlib.sha256((ROOT/"docs/R36_AMPLIFY_FIXED_BUDGET_PROTOCOL.md").read_bytes()).hexdigest(),
            "implementation_sha256":hashlib.sha256((ROOT/"src/axiom_gtc/amplitude_amplify_r36.py").read_bytes()).hexdigest(),
            "python":platform.python_version(),"numpy":np.__version__,"cases":rows,"totals":totals}
    out=ROOT/"docs/evidence/r36-amplify/fixed_budget.json"
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(totals,flush=True)


if __name__=="__main__":
    main()
