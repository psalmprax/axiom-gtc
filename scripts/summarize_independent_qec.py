"""Reproduce the independent QEC comparisons from saved JSON and sample files."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from benchmark_tesseract_reference import interval
ROOT=Path(__file__).resolve().parents[1]/"docs/evidence/independent-qec-check"
def aggregate(receipt,root):
    rows=receipt["rows"];out={"arm":rows[0]["arm"],"rate":rows[0]["profile"]["cnot"],"correlated_idle":rows[0]["profile"]["correlated_idle"],
                              "data":rows[0]["data"],"logical":rows[0]["logical"],"total_wires":rows[0]["total_wires"],"shots":sum(r["shots"] for r in rows),"decoders":{}}
    for r in rows:
        if "sample_file" in r:
            with np.load(root/"samples"/r["sample_file"],allow_pickle=False) as z:
                assert len(z["detectors"])==r["shots"]
                assert hashlib.sha256(z["detectors"].tobytes()).hexdigest()==r["detector_sha256"]
                assert hashlib.sha256(z["truth"].tobytes()).hexdigest()==r["truth_sha256"]
    for k in rows[0]["results"]:
        vals=[r["results"][k] for r in rows]
        if all("failures" in x for x in vals):
            f=sum(x["failures"] for x in vals);n=sum(x["shots"] for x in vals)
            out["decoders"][k]={"failures":f,"shots":n,"fraction":f/n,"wilson_95":interval(f,n),"logical_bit_failures":sum(x["logical_bit_failures"] for x in vals),"decode_seconds":sum(x["decode_seconds"] for x in vals)}
        else:out["decoders"][k]={"status":"refused","reason":vals[0].get("reason")}
    out["paired_vs_native"]={k:{p:sum(r["paired_vs_native"][k][p] for r in rows) for p in ("rescued","regressed")} for k in rows[0]["paired_vs_native"]}
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=ROOT);a=p.parse_args()
    d=a.root
    main=[aggregate(json.load(open(f)),d) for f in sorted(d.glob("main-*.json"))]
    high=[aggregate(json.load(open(f)),d) for f in sorted(d.glob("high-split-*.json"))]
    control=aggregate(json.load(open(d/"correlated-control.json")),d)
    ref=json.load(open(d/"reference.json"));audit=json.load(open(d/"fault-audit.json"))
    print(json.dumps({"scope":"independent fixed CSS memory not adaptive correction, physical hardware or FT proof",
          "main":main,"high_split_repeat":high,"correlated_control":control,"reference":ref,"single_fault_checks":sum(a["checks"] for r in audit["rows"] for a in r["results"]),
          "main_total_basis_specific_shots":sum(r["shots"] for r in main),"repeat_total_basis_specific_shots":sum(r["shots"] for r in high)},indent=2))
