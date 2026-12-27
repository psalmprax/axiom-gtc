"""Preservation of R14's actual connected 64-wire noncommuting low-width benchmark."""
import random,time,json,statistics,sys
from pathlib import Path
# R14 source benchmark exists in the previous checkpoint, no remote access.
prev=Path(__file__).resolve().parents[1]/'r14-simulator';sys.path.insert(0,str(prev))
from benchmark import core_circuit,cx_word
from axiom_gtc.quadratic_magic_portfolio import basis_query_portfolio as new
from axiom_gtc.affine_path_portfolio import basis_query_portfolio as old
n=64;rng=random.Random(14137+n);core=core_circuit(n);tail=[('CX',*rng.sample(range(n),2)) for _ in range(4*n)];g=core+tail;before=([0]+[1<<i for i in range(n)]+[(1<<rng.randrange(n))^(1<<rng.randrange(n)) for _ in range(255)])[:128];ids=[cx_word(w,tail) for w in before];times={'R14':[],'R15':[]};routes={};v0=None
for _ in range(2):
 for name,fn in [('R15',new),('R14',old)]:
  t=time.perf_counter();v,r=fn(n,g,ids,max_table_entries=4096);times[name].append(time.perf_counter()-t);routes[name]=r['route'];assert v0 is None or v==v0;v0=v
  if name=='R15':fail=r.get('r15_refusal',[]);selection=r.get('r15_selection')
row={'scope':'exact prior R14 64-wire low-width connected core + hidden 256-CX tail, all 128 output amplitudes preserved','gates':len(g),'exact_matches':len(ids),'routes':routes,'r15_refusal':fail,'r15_selection':selection,'timings':times,'median_s':{k:statistics.median(v) for k,v in times.items()}};Path(__file__).with_name('fallback-receipt.json').write_text(json.dumps(row,indent=2));print(row)
