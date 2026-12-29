"""Independent native KMB bridge replay of paired extraction plus marker."""
from pathlib import Path
import argparse,importlib.util,json
from random import Random
import kickmix as km
from axiom_gtc import r45_projective as R
from scripts.benchmark_r46_kickmix_bridge import run,sha,synd

def load(name,path):
    spec=importlib.util.spec_from_file_location("axiom_gtc."+name,path)
    module=importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module

def main():
    a=argparse.ArgumentParser();a.add_argument("out",type=Path);a.add_argument("source",type=Path);args=a.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    div=args.source/"r47_division_credit.py";pair=args.source/"r47_extraction_debt.py"
    source_hashes={p.name:sha(p) for p in (div,pair)}
    for name in ("r45_projective.py","r46_projected_tensor.py"):
        local=Path(R.__file__).parent/name;root=args.source/name
        if sha(local)!=sha(root):raise ArithmeticError("source dependency mismatch")
        source_hashes[name]=sha(local)
    load("r47_division_credit",div);module=load("r47_extraction_debt",pair)
    m=35;r=Random(471864);xs=[];ys=[];attempts=0
    while len(xs)<64:
        attempts+=1;err={R.F.anti[j]:r.randrange(1,4096) for j in r.sample(range(4095),m)};S=synd(err,m)
        try:exact,heads,c,*_=R.direct_error_values(S,False)
        except (ValueError,AssertionError):continue
        assert exact==err
        xs.append(sum(v<<(i*12) for i,v in enumerate(S)));ys.append(sum(v<<(i*24) for i,v in enumerate(heads))|(c<<(24*m)))
    mark=(("PZ",(0,),(1,)),("CZ",(12,24),()),("PZ",(27,),(0,)),("CZ",(311,839),()))
    cb={0:0xaaaaaaaaaaaaaaaa,1:(1<<64)-1}
    want=sum((((y&1)^(((y>>12)&1)&((y>>24)&1))^(((y>>27)&1)&((cb[0]>>i)&1))^(((y>>311)&1)&((y>>839)&1)))<<i) for i,y in enumerate(ys))
    b=R.Emitter();b.cbit=2
    receipt=run(args.out,"paired-extraction-division-credit",module.paired_extraction(m,b,mark,division_credit=True),889,"memo",xs,xs,want,cb,seed=472164)
    receipt.update(source_hashes=source_hashes,seed_panel=471864,attempts=attempts,refused=attempts-64,
       mark=mark,kickmix_sha256=sha(km.__file__),scope="paired generic full-weight extraction + fixed nontrivial diagonal marker + restoration; not complete decoder")
    (args.out/"paired-extraction-official-summary.json").write_text(json.dumps(receipt,indent=2)+"\n")
    (args.out/"paired-extraction-panel.json").write_text(json.dumps(dict(seed=471864,attempts=attempts,inputs=[hex(x) for x in xs],expected_phase=hex(want)),indent=2)+"\n")
if __name__=="__main__":main()
