"""Matched end-to-end route timings including both independent checkers."""
import random,time,statistics,json
from pathlib import Path
from benchmark import dense_matrix,magic_masks,parity_gadget,cnot_word,magic_expansion,graph_reference
from axiom_gtc.exact_frame_simulator import Cyclo
from axiom_gtc.quadratic_magic_portfolio import basis_query_portfolio as new
from axiom_gtc.affine_path_portfolio import basis_query_portfolio as old
n=16;m=4;seed=15016;rng=random.Random(seed);h=n//2;mat,solve=dense_matrix(h,rng);magic=magic_masks(n,m,rng);g=[('H',i) for i in range(n)]+[('CZ',i,h+j) for i,row in enumerate(mat) for j in range(h) if row>>j&1]
for mask,k in magic:g+=parity_gadget(mask,k,n)
g += [('H',i) for i in range(n)];tail=[]
for _ in range(3*n):
 off=rng.choice((0,h));i,j=rng.sample(range(h),2);tail.append(('CX',off+i,off+j))
g+=tail;words=[rng.getrandbits(n) for _ in range(128)];words[0]=0;ids=[cnot_word(w,tail) for w in words];exp=magic_expansion(magic);expected=[Cyclo(graph_reference(w,h,exp,solve),h+m) for w in words];timings={'R14':[],'R15':[]};routes={}
for rep in range(3):
 for name,fn in ([('R15',new),('R14',old)] if rep%2==0 else [('R14',old),('R15',new)]):
  t=time.perf_counter();v,r=fn(n,g,ids);timings[name].append(time.perf_counter()-t);routes[name]=r['route'];assert v==expected;print(name,timings[name][-1],flush=True)
assert routes['R15']=='R15-quadratic-magic';mm={k:statistics.median(v) for k,v in timings.items()};r={'queries':len(ids),'exact_matches':len(ids),'gates':len(g),'routes':routes,'timings':timings,'median_s':mm,'median_speedup':mm['R14']/mm['R15'],'fastest_old_over_slowest_new':min(timings['R14'])/max(timings['R15']),'scope':'same source circuit, both full compiler routes and independent verification included, interleaved shared CPU host'};Path(__file__).with_name('selected-timing.json').write_text(json.dumps(r,indent=2));print(r)
