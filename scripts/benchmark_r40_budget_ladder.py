"""Diagnostic budget ladder on all three original 64-wire trees and 64/96/128 local cases."""
import argparse,time,json
from pathlib import Path
from benchmark_r39_shared_flow import fixture
from axiom_gtc.r40_stream_flow import observables_streamed_flow
def main(path):
    out=[]
    for seed in (38005,38105,38205,39009,39010,39011):
        f=fixture(seed)
        for cap in (4096,2048):
            t=time.perf_counter();a=observables_streamed_flow(f["n"],f["ops"],f["obs"],max_live_entries=cap,max_table_entries=cap)
            row=dict(seed=seed,n=f["n"],budget=cap,seconds=time.perf_counter()-t,admitted=sum(x["admitted"] for x in a["results"]),
                queries=len(f["obs"]),peak=a["peak_live_entries"],values=[x.get("estimate") if x["admitted"] else None for x in a["results"]],
                modes=[dict(mode=x.get("mode"),chunks=x.get("query_chunks"),slices=x.get("slices"),admitted=x.get("admitted")) for x in a["attempts"]])
            out.append(row);print(seed,cap,row["admitted"],row["peak"],row["seconds"],flush=True)
            path.write_text(json.dumps(dict(rows=out),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();main(a.out)
