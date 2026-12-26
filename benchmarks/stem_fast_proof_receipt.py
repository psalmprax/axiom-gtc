"""Lossless semantic packing of repeated per-case invariants in execution receipts."""
import argparse, copy, gzip, json
from pathlib import Path
def pack(raw):
    out=copy.deepcopy(raw)
    for panel in out["results"].values():
        for model in panel.values():
            for cap,arms in list(model.items()):
                reference=[{k:v for k,v in row.items() if k!="seconds"} for row in arms["base"]["runs"][0]["rows"]]
                for arm in arms.values():
                    for run in arm["runs"]:
                        rows=run.pop("rows")
                        if [{k:v for k,v in r.items() if k!="seconds"} for r in rows]!=reference:raise ValueError("invariant mismatch")
                        run["row_seconds"]=[r["seconds"] for r in rows]
                model[cap]={"invariant_rows":reference,"arms":arms}
    return out
def unpack(packed):
    out=copy.deepcopy(packed)
    for panel in out["results"].values():
        for model in panel.values():
            for cap,item in list(model.items()):
                rows=item["invariant_rows"]
                for arm in item["arms"].values():
                    for run in arm["runs"]:
                        times=run.pop("row_seconds")
                        if len(times)!=len(rows):raise ValueError("row times mismatch")
                        run["rows"]=[{**r,"seconds":t} for r,t in zip(rows,times)]
                model[cap]=item["arms"]
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("input",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    raw=json.loads(a.input.read_bytes());packed=pack(raw)
    if unpack(packed)!=raw:raise ValueError("semantic receipt loss")
    a.output.write_bytes(gzip.compress(json.dumps(packed,separators=(",",":")).encode(),mtime=0))
