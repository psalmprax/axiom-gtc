"""Matched route timing including final independent symbolic verification."""
import random,time,statistics,json
from pathlib import Path
from benchmark import core_circuit,cx_word,MPS,metrics
from axiom_gtc.affine_path_portfolio import basis_query_portfolio
from axiom_gtc.exact_separator_tensor import SeparatorTensorSimulator
from axiom_gtc.exact_parity_quotient_tensor import ParityQuotientTensorSimulator
n=8;rng=random.Random(14137+n);core=core_circuit(n);tail=[('CX',*rng.sample(range(n),2)) for _ in range(4*n)];g=core+tail;before=([0]+[1<<i for i in range(n)]+[(1<<rng.randrange(n))^(1<<rng.randrange(n)) for _ in range(255)])[:128];ids=[cx_word(w,tail) for w in before];ref=MPS(n).run(core);expected=[ref.amplitude(w) for w in before];limits=dict(max_table_entries=4096,max_live_entries=262144,max_work=20_000_000);timings={'R14':[],'R13-separator':[],'R13-parity-quotient':[]};exact={};route=None
for rep in range(3):
 for name in (['R14','R13-separator','R13-parity-quotient'] if rep%2==0 else ['R13-parity-quotient','R13-separator','R14']):
  t=time.perf_counter()
  if name=='R14':v,route=basis_query_portfolio(n,g,ids,**limits)
  else:
   cls=SeparatorTensorSimulator if name=='R13-separator' else ParityQuotientTensorSimulator;h=cls(n,**limits).run(g);v=[h.basis_amplitude(i) for i in ids]
  timings[name].append(time.perf_counter()-t);exact[name]=v;assert metrics(v,expected)['max_abs_error']<2e-10;print(name,timings[name][-1],flush=True)
assert exact['R14']==exact['R13-separator']==exact['R13-parity-quotient'];m={k:statistics.median(v) for k,v in timings.items()};row={'queries':len(ids),'exact_matches':len(ids),'full_compiler_route':route['route'],'phase_verification_products':route['metrics']['phase_verification_products'],'timings':timings,'median_s':m,'median_speedups':{k:v/m['R14'] for k,v in m.items() if k!='R14'},'minimum_old_over_maximum_new':{k:min(v)/max(timings['R14']) for k,v in timings.items() if k!='R14'},'scope':'same 8-wire noncommuting circuit, 136 gates, 32 distant CX, same resource caps, all compile/routing/verification/query operations included, interleaved shared CPU host'};Path(__file__).with_name('selected-timing.json').write_text(json.dumps(row,indent=2));print(row,flush=True)
