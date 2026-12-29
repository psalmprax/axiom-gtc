"""Reproducible scope-matched benchmark; run PYTHONPATH=src python ..."""
import json, random,time,statistics
from pathlib import Path
import numpy as np
from axiom_gtc.code_compiled_tensor import PolarCSS,CodeCompiledPhase
from axiom_gtc.continuum_phase_features import PhasePolynomial


def run(level,depth=64,queries=8):
    rng=random.Random(260708396+level);start=time.perf_counter();c=PolarCSS(level);s=CodeCompiledPhase(c)
    t_init=time.perf_counter()-start
    start=time.perf_counter()
    for _ in range(depth):
        cols=[1<<i for i in range(level)]
        a,b=rng.sample(range(level),2);cols[a]^=cols[b]
        if rng.randrange(2):cols[a],cols[b]=cols[b],cols[a]
        s.permute(c.linear_permutation(cols));s.diagonal([0]+[rng.randrange(8) for j in range(1,c.n)])
    # Ensure a magic-rich nontrivial final panel, not accidental Clifford/zero phases.
    e=s.physical_exponents();s.diagonal([0]+[(rng.choice((1,3,5,7))-e[j])%8 for j in range(1,c.n)])
    evolve=time.perf_counter()-start
    obs=[]
    for i in range(queries):
        x=rng.getrandbits(c.k) or 1
        active=[j for j in range(1,c.n) if (c.phase_mask(j)&x).bit_count()%2]
        z=c.phase_mask(rng.choice(active)) if i%2 else 0
        obs.append((x,z))
    enc_times=[];dec_times=[];observe_times=[]
    for _ in range(3):
        start=time.perf_counter(); wires=[c.encode(x) for x,z in obs];enc_times.append(time.perf_counter()-start)
        start=time.perf_counter(); decoded=[c.decode(w) for w in wires];dec_times.append(time.perf_counter()-start)
        assert decoded==[x for x,z in obs]
        start=time.perf_counter(); exact=[s.expectation(x,z) for x,z in obs];observe_times.append(time.perf_counter()-start)
    t_observe=statistics.median(observe_times)
    start=time.perf_counter(); dp=[s.expectation_dp(x,z) for x,z in obs];t_dp=time.perf_counter()-start
    assert exact==dp
    max_err=None; old={}
    if c.n<=256:
        ctimes=[];etimes=[]
        for _ in range(3):
            start=time.perf_counter(); terms=s.logical_phase_terms(); masks=tuple(m for m,e in terms); ids=tuple(e-1 for m,e in terms)
            plan=PhasePolynomial(c.k,masks,obs,angle_ids=ids);ctimes.append(time.perf_counter()-start)
        t_compile=statistics.median(ctimes)
        angles=np.array([[-(i+1)*np.pi/4 for i in range(plan.angle_count)]])
        for _ in range(5):
            start=time.perf_counter();values=plan.evaluate(angles)[0];etimes.append(time.perf_counter()-start)
        t_eval=statistics.median(etimes)
        max_err=max(abs(complex(a)-b) for a,b in zip(exact,values))
        assert max_err<1e-10
        old={'compile_s':t_compile,'evaluate_s':t_eval,'nullities':plan.nullities,'nodes':len(plan.nodes),'terms':len(plan.terms),'max_error':max_err}
    return {'level':level,'physical':c.n,'logical':c.k,'depth':depth,'encoder_CX':c.n*level//2,'decode_CX':c.n*level//2,
            'bond_cap':s.bond_cap,'implicit_tensor_parameters':s.implicit_tensor_parameters,'exact_DP_integer_cells':c.n*8,
            'dense_logical_state_bytes':str(16*(1<<c.k)),'init_s':t_init,'evolve_s':evolve,'observe_s':t_observe,
            'queries':queries,'encode_masks_s':statistics.median(enc_times),'decode_masks_s':statistics.median(dec_times),'dp_s':t_dp,'nonzero':sum(a.real_sign()!=0 for a in exact),'max_existing_error':max_err,'existing':old}

if __name__=='__main__':
    rows=[run(i) for i in range(3,11)]
    print(json.dumps(rows,indent=2))
