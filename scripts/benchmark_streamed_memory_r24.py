"""Memory-matched audit of every R22 program with a refused bounded query."""
import argparse,gc,gzip,json,time,tracemalloc
from pathlib import Path
from axiom_gtc.continuous_heisenberg import compile_continuous,expectation,certified_trig
from axiom_gtc.certified_affine_state import prepare_affine
from axiom_gtc.streamed_affine_state import prepare_streamed_affine
from benchmark_joint_observable_r22 import family,primitive,targets
ROOT=Path(__file__).resolve().parents[1]
def measure(fn):
    certified_trig.cache_clear();gc.collect()
    tracemalloc.start();t=time.perf_counter();rows=fn();sec=time.perf_counter()-t
    peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
    return {"traced_peak_bytes":peak,"traced_seconds":sec,"rows":rows}
def slim(r):
    return {k:r[k] for k in ("lower","upper","estimate","diameter","admitted")}
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    frozen=json.loads(gzip.open(ROOT/"benchmarks/joint_observable_r22/validation.json.gz","rt").read())
    rows=[]
    for old in frozen["cases"]:
        refused=[i for i,v in enumerate(old["certified_observables"]) if not v["admitted"]]
        if not refused:continue
        qc=family(old["family"],old["input_wires"],old["seed"])
        obs=targets(qc.num_qubits,old["seed"]);p=compile_continuous(qc.num_qubits,primitive(qc))
        assert [list(v) for v in obs]==old["observables"]
        refs=[v["reference"] for v in old["certified_observables"]]
        def heis():
            return [slim(expectation(p,x,z,max_terms=512,tolerance=1e-6)) for x,z in obs]
        def affine(stream):
            s=(prepare_streamed_affine(p,max_coefficients=4096,chunk=128) if stream else prepare_affine(p,max_coefficients=4096))
            return [slim(s.expectation(x,z)) for x,z in obs]
        oldh=measure(heis);newa=measure(lambda:affine(False));news=measure(lambda:affine(True))
        for route in (oldh,newa,news):
            for r,ref in zip(route["rows"],refs):
                assert r["lower"]-2e-8<=ref<=r["upper"]+2e-8
        matched=news["traced_peak_bytes"]<=oldh["traced_peak_bytes"]
        row={"family":old["family"],"wires":old["input_wires"],"seed":old["seed"],"previous_refused_indices":refused,
             "heisenberg_512":oldh,"affine_4096":newa,"streamed_4096":news,"within_old_measured_memory":matched,
             "previously_refused_now_admitted":sum(news["rows"][i]["admitted"] for i in refused),
             "memory_matched_new_admissions":sum(news["rows"][i]["admitted"] for i in refused) if matched else 0}
        rows.append(row)
        print(row["family"],row["wires"],"memory",oldh["traced_peak_bytes"],newa["traced_peak_bytes"],news["traced_peak_bytes"],"refused→admitted",len(refused),row["previously_refused_now_admitted"],"matched",matched,flush=True)
        a.out.write_text(json.dumps({"scope":"all programs with any R22 refusal; same six requested outputs, cold trig cache; Python-traced peak allocations, not RSS or a hard coefficient cap","rows":rows},separators=(",",":"),allow_nan=False)+"\n")
if __name__=="__main__":main()
