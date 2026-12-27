"""Matched portfolio cold timings, including compile, routing, verification, batch queries."""
import random,math,time,json,statistics
from pathlib import Path
from benchmark import chain_terms,clifford_twist,forward,chain_reference,diagonal_phase,metrics
from axiom_gtc.nullspace_portfolio import compile_portfolio as old
from axiom_gtc.walsh_portfolio import compile_walsh_portfolio as new
rng=random.Random(13717);n=10
f=[rng.choice([-3,-2,-1,1,2,3]) for _ in range(n)];e=[rng.choice([-3,-2,-1,1,2,3]) for _ in range(n-1)];terms=chain_terms(f,e);czs=[tuple(rng.sample(range(n),2)) for _ in range(2*n)];cxs=[tuple(rng.sample(range(n),2)) for _ in range(3*n)];ss=rng.getrandbits(n);b0=rng.getrandbits(n);words=clifford_twist(terms,czs,cxs,ss);initial=forward(b0,cxs);t=math.pi/2-.012;target=0
for w,x,z in terms:
    if w%2:target^=x
deltas=([target]+[target^(1<<i) for i in range(n)]+[target^(1<<rng.randrange(n))^(1<<rng.randrange(n)) for _ in range(255)])[:256];ids=[forward(b0^d,cxs) for d in deltas];ref=[chain_reference(f,e,d,t)*diagonal_phase(d^b0,czs,ss)*diagonal_phase(b0,czs,ss).conjugate() for d in deltas];timings={'R12':[],'R13':[]};routes={}
for rep in range(3):
    for key,fn in ([('R12',old),('R13',new)] if rep%2 else [('R13',new),('R12',old)]):
        start=time.perf_counter();h,route=fn(n,words,initial);vals=h.amplitudes(ids,t) if hasattr(h,'amplitudes') else [h.amplitude(i,t) for i in ids];elapsed=time.perf_counter()-start;timings[key].append(elapsed);routes[key]=route;assert metrics(vals,ref)['max_abs_error']<2e-12;print(key,rep,elapsed,flush=True)
v={k:statistics.median(v) for k,v in timings.items()};r={'timings':timings,'median_s':v,'median_ratio':v['R12']/v['R13'],'min_r12_over_max_r13':min(timings['R12'])/max(timings['R13']),'routes':routes,'queries':len(ids),'scope':'same hidden Clifford 10-wire Hamiltonian, full compiler + route and numerical query wall time, interleaved, shared CPU host'};Path(__file__).with_name('selected-timing.json').write_text(json.dumps(r,indent=2));print(r)
