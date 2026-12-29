"""Proof-first circuit selection with T, CNOT and physical-operation depth.

The R38 parity identities optimize odd cubic signature entries, not all
logical gate resources. Restore exact even phases, synthesize all parities
with the same deterministic parity walk, then expose the resource frontier.
A hard resource cap refuses instead of replacing the user's objective.
"""
from .intrinsic_phase_rank import stream_phase_signature,fast_phase_certificate,_coefficients,_odd_tensor
from .continuous_heisenberg import PhaseAngle as A
from .verified_tensor_pair_elimination import restore_phase,pair_eliminate
from .pauli_subspace_compiler import diagonal_walk
from .r38_collective_phase import optimize_collective
from .r38_affine_flat import optimize_flats
from .r38_neutral_geometry import escape_neutral
from .r38_intrinsic_projection import best_projection

def _cost(n,program):
    cx=t=0;ready=[0]*n
    for op,*w in program:
        if op=='CX':q=tuple(w);cx+=1
        elif op=='R' and w[0]==0 and w[1].bit_count()==1:
            q=(w[1].bit_length()-1,);a=w[2];t+=bool(_coefficients(((w[1],a),)).get(w[1],0)&1)
        else:raise ValueError('local CNOT and pi/4 phase grammar only')
        d=max(ready[i] for i in q)+1
        for i in q:ready[i]=d
    return (t,cx,max(ready,default=0))

def phase_frontier(n,program,candidates):
    program=tuple(program);sig=stream_phase_signature(n,program)
    if sig.shift or sig.rows!=tuple(1<<i for i in range(n)):raise ValueError('diagonal phase law only')
    coeff=_coefficients(sig.phases);base=tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(coeff.items()))
    proof=fast_phase_certificate(sig);odd=tuple(m for m,k in coeff.items() if k&1);target=_odd_tensor(odd)
    out={}
    for name,masks in [('baseline',odd)]+list(candidates.items()):
        masks=tuple(masks)
        if any(type(x) is not int or not 0<x<1<<n for x in masks) or len(set(masks))!=len(masks) or _odd_tensor(masks)!=target:raise ValueError('invalid phase tensor')
        law=base if name=='baseline' else restore_phase(n,program,masks)
        circuit=diagonal_walk(law)
        if fast_phase_certificate(stream_phase_signature(n,circuit))!=proof:raise ArithmeticError('independent phase circuit certificate')
        cost=_cost(n,circuit)
        if cost[0]!=len(masks):raise ArithmeticError('odd local phase census')
        out[name]=dict(cost=cost,circuit=circuit,law=law,verified=True)
    frontier=tuple(k for k,v in out.items() if not any(all(a<=b for a,b in zip(u['cost'],v['cost'])) and u['cost']!=v['cost'] for u in out.values()))
    return dict(frontier=frontier,options=out)

def compile_phase_law(n,program,*,t_cap=None,cx_cap=None,depth_cap=None,enable_neutral=False):
    for cap in (t_cap,cx_cap,depth_cap):
        if cap is not None and (type(cap) is not int or cap<0):raise ValueError('resource cap')
    program=tuple(program);sig=stream_phase_signature(n,program)
    if sig.shift or sig.rows!=tuple(1<<i for i in range(n)):raise ValueError('diagonal only')
    m=tuple(z for z,k in _coefficients(sig.phases).items() if k&1)
    if len(m)>256:raise ValueError('bounded odd parity count')
    opts={
      'pair':pair_eliminate(n,m,max_pairs=1500,max_rounds=12,witness_cap=8,lookahead=2)['masks'],
      'collective':optimize_collective(n,m)['masks'],
      'intrinsic':best_projection(n,m)['masks']}
    refusals={}
    if len(m)<=160:opts['flat']=optimize_flats(n,m)['masks']
    else:refusals['flat']='triple census input cap'
    if enable_neutral:opts['neutral']=escape_neutral(n,m)['masks']
    r=phase_frontier(n,program,opts);caps=(t_cap,cx_cap,depth_cap)
    feasible=[k for k in r['frontier'] if all(a is None or b<=a for a,b in zip(caps,r['options'][k]['cost']))]
    selected=min(feasible,key=lambda k:r['options'][k]['cost']) if feasible else None
    return dict(**r,refusals=refusals,admitted=selected is not None,selected_route=selected,
                circuit=r['options'][selected]['circuit'] if selected else None)
