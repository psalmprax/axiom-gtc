"""Reproduce the supplemental holdout Aer and wider native-gate reference retry."""
import argparse,concurrent.futures,json
from pathlib import Path
from benchmark_r40_stream_flow import run,fixture
def main(path,wide):
    cases=[(s,"gate",60) for s in (40009,40011)] if wide else [(s,"aer-dense" if fixture(s)["n"]<=20 else "aer-mps-dfs",15) for s in range(40100,40106)]
    out={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(run,s,k,8192,t) for s,k,t in cases]):
            s,k,v=fut.result();out.setdefault(s,{})[k]=v
            print(s,k,v["status"],v.get("seconds"),flush=True)
            path.write_text(json.dumps(dict(rows=[dict(seed=s,routes=v) for s,v in sorted(out.items())]),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--wide",action="store_true");a=p.parse_args();main(a.out,a.wide)
