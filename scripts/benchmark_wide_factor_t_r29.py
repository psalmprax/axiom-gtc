"""Wide exact per-factor minima with a cross-factor terminal map.
Independent concrete basis-phase replay and PyZX phase-block optimization.
"""
import argparse,json,random,time,signal
from pathlib import Path
import numpy as np
import pyzx
from qiskit import qasm2
from axiom_gtc.modular_phase_geometry import factorized_exact_t,phase_congruence
from axiom_gtc.affine_phase_network import phase_signature,synthesize_affine_phase
from axiom_gtc.pauli_subspace_compiler import diagonal_walk
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from benchmark_modular_t_r29 import ct,score

def concrete_rows(q):
    out=[]
    for inst in q.data:
        op=inst.operation.name;w=tuple(q.find_bit(v).index for v in inst.qubits)
        if op in ('rz','p','u1'):
            val=float(inst.operation.params[0]);k=round(val/(np.pi/4));assert abs(val-k*np.pi/4)<1e-8;out.append(('phase',w[0],k))
        elif op in ('z','s','sdg','t','tdg'):out.append(('phase',w[0],{'z':4,'s':2,'sdg':-2,'t':1,'tdg':-1}[op]))
        else:out.append((op,*w))
    return out

def basis_action(rows,x):
    exp=0
    for op,*w in rows:
        if op=='cx':x^=((x>>w[0])&1)<<w[1]
        elif op=='x':x^=1<<w[0]
        elif op=='swap':
            a,b=w
            if ((x>>a)^(x>>b))&1:x^=(1<<a)|(1<<b)
        elif op=='phase':exp+=w[1]*((x>>w[0])&1)
        elif op=='cz':exp+=4*int(all(x>>i&1 for i in w))
        else:raise ValueError('unsupported independent basis evaluator '+op)
    return x,exp%8

def run(n,seed):
    rr=random.Random(seed);phases=[]
    for i in range(0,n,4):
        # Full 4-dimensional identity hidden behind random nontrivial phases.
        basis=[1<<(i+j) for j in range(4)];
        for _ in range(8):
            a,b=rr.sample(range(4),2);basis[b]^=basis[a]
        masks=[0]
        for v in basis:masks+=[x^v for x in masks]
        phases.extend(('R',0,m,A.pi(1,4)) for m in masks[1:]);phases.extend(('R',0,m,A.pi(rr.randrange(1,8),4)) for m in rr.sample(masks[1:],5))
    terminal=tuple(('CX',i,i+1) for i in range(3,n-1,4))+tuple(('X',i) for i in range(0,n,16));p=tuple(phases)+terminal;q=ct(n,p);r=factorized_exact_t(n,p);assert r['all_factors_exact'];b=ct(n,r['program']);assert phase_congruence(phase_signature(n,p))==phase_congruence(phase_signature(n,r['program']))
    # R28 factor compiler on phase prefix, followed by identical terminal
    # cross-factor affine map; this is stronger than its whole-width fallback.
    old=synthesize_affine_phase(n,tuple(phases),exact_cap=0);options={k:ct(n,v+terminal) for k,v in old['options'].items()};options['R23_diagonal_walk']=ct(n,diagonal_walk(phases)+terminal)
    # Independent concrete check of all unit vectors, each factor's 16 bit
    # assignments, and held-out random whole-register inputs.
    inputs=[0,(1<<n)-1]+[1<<i for i in range(n)]+[v<<j for j in range(0,n,4) for v in range(16)]+[rr.getrandbits(n) for _ in range(384)]
    qrows=concrete_rows(q);refs=[basis_action(qrows,x) for x in inputs]
    def valid(c):
        rows=concrete_rows(c);d=[basis_action(rows,x) for x in inputs];assert d==refs;return score(c)
    previous={k:valid(v) for k,v in options.items()};new=valid(b);external={};refused=[]
    try:
        signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('wide external optimization capped at 30 s')));signal.alarm(30)
        z=pyzx.Circuit.from_qasm(qasm2.dumps(q));z=pyzx.optimize.phase_block_optimize(z).to_basic_gates();c=qasm2.loads(z.to_qasm());external['pyzx_phase_block']=valid(c)
    except Exception as e:refused.append({'route':'pyzx_phase_block','reason':type(e).__name__+': '+str(e)[:200]})
    finally:signal.alarm(0)
    return {'wires':n,'factor_count':len(r['factors']),'exact_factor_minima':r['factors'],'original_t':r['original_t'],'factor_minimum_t':r['factor_minimum_t'],'r28':previous,'r29':new,'external':external,'external_refused':refused,'basis_phase_checks_per_route':len(inputs)}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();rows=[]
    for n in (64,128):
        t=time.perf_counter();print("starting",n,flush=True);r=run(n,123981+n);rows.append(r);a.out.write_text(json.dumps({'scope':'exact modulo-8 per-factor phase grammar; no cross-factor optimality','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(n,r['original_t'],r['factor_minimum_t'],r['r28'],r['r29'],r['external'],r['external_refused'],time.perf_counter()-t,flush=True)
