"""Exact <=6-bit phase-grammar T minima vs R28 and independent PyZX.
Broad fixed phase polynomial challenges, no generic Clifford+T optimality claim.
"""
import argparse,json,random,time
from pathlib import Path
import numpy as np
import pyzx
from qiskit import QuantumCircuit,qasm2
from qiskit.quantum_info import Operator
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.affine_phase_network import phase_signature,synthesize_affine_phase
from axiom_gtc.modular_phase_geometry import exact_minimum_t,modular_phase_options,phase_congruence,_split
from axiom_gtc.modular_symplectic import modular_symplectic_candidates
from axiom_gtc.native_pauli_emission import native_pauli_rows
from axiom_gtc.full_unitary_r28 import full_unitary_r28_candidates


def ct(n,program):
    q=QuantumCircuit(n)
    for op,*w in program:
        if op=='R':
            x,z,a=w;a=a if isinstance(a,A) else A.radians(a);k,r=_split(a)
            if r!=A():raise ValueError('not exact Clifford+T')
            bits=[i for i in range(n) if (x|z)>>i&1]
            if not bits:continue
            target=bits[-1]
            for i in bits:
                if x>>i&1:
                    if z>>i&1:q.sdg(i)
                    q.h(i)
            for i in bits[:-1]:q.cx(i,target)
            for gate in {0:(),1:('t',),2:('s',),3:('s','t'),4:('z',),5:('z','t'),6:('sdg',),7:('tdg',)}[k]:getattr(q,gate)(target)
            for i in reversed(bits[:-1]):q.cx(i,target)
            for i in reversed(bits):
                if x>>i&1:
                    q.h(i)
                    if z>>i&1:q.s(i)
        else:getattr(q,op.lower())(*w)
    return q


def score(q):
    normalized=QuantumCircuit(q.num_qubits);t=0
    for inst in q.data:
        op=inst.operation.name;w=[q.find_bit(v).index for v in inst.qubits]
        if op=='cz':normalized.h(w[1]);normalized.cx(*w);normalized.h(w[1])
        elif op=='swap':normalized.cx(*w);normalized.cx(*reversed(w));normalized.cx(*w)
        elif op in ('t','tdg'):t+=1;normalized.append(inst.operation,w)
        elif op in ('rz','p','u1'):
            a=float(inst.operation.params[0]);k=round(a/(np.pi/4));assert abs(a-k*np.pi/4)<1e-8
            t+=k&1;normalized.append(inst.operation,w)
        else:normalized.append(inst.operation,w)
    return {'t':t,'cx':int(normalized.count_ops().get('cx',0)),'depth':normalized.depth(),'gates':len(normalized.data)}


def run(n,seed,kind):
    rng=random.Random(seed)
    if kind=='dense':p=tuple(('R',0,m,A.pi(rng.randrange(8),4)) for m in range(1,1<<n))
    elif kind=='sparse':p=tuple(('R',0,m,A.pi(rng.randrange(1,8),4)) for m in rng.sample(range(1,1<<n),min(2*n+3,(1<<n)-1)))
    else:
        # Hidden modulo-8 identity perturbations on an actual nontrivial base.
        basis=[1<<i for i in range(n)];
        for _ in range(3*n):
            a,b=rng.sample(range(n),2);basis[b]^=basis[a]
        span=[0]
        for b in basis[:4]:span += [x^b for x in span]
        p=tuple(('R',0,m,A.pi(1,4)) for m in span[1:])+tuple(('R',0,m,A.pi(rng.randrange(1,8),4)) for m in rng.sample(range(1,1<<n),n))
    # Add a nontrivial terminal affine permutation and dirty offset.
    p+=tuple(('CX',*rng.sample(range(n),2)) for _ in range(n))+ (('X',rng.randrange(n)),)
    sig=phase_signature(n,p);q=ct(n,p);u=Operator(q).data;old={};new={};ext={};refused=[]
    def add(name,c,d):
        v=Operator(c).data;phase=np.vdot(u,v)/len(u);err=float(np.max(np.abs(v-phase*u)))
        if err>1e-8:refused.append({'route':name,'error':err});return
        d[name]={**score(c),'max_error':err}
    add('original',q,old)
    for k,row in synthesize_affine_phase(n,p,exact_cap=0)['options'].items():add(k,ct(n,row),old)
    start=time.perf_counter();exact=exact_minimum_t(sig,state_cap=1<<22);search=time.perf_counter()-start;assert exact is not None
    for k,r in modular_phase_options(n,p,exact_t_state_cap=1<<22).items():add(k,ct(n,r['program']),new)
    for k,fn in [('pyzx_phase_block',pyzx.optimize.phase_block_optimize),('pyzx_full_optimize',pyzx.optimize.full_optimize)]:
        z=pyzx.Circuit.from_qasm(qasm2.dumps(q));
        try:zz=fn(z).to_basic_gates();add(k,qasm2.loads(zz.to_qasm()),ext)
        except Exception as e:refused.append({'route':k,'error':type(e).__name__+': '+str(e)[:200]})
    # Old phase grammar does not rewrite parity congruences; the exact T result
    # itself is a lower bound, even if a different unrestricted synthesis could beat it.
    result={'wires':n,'seed':seed,'kind':kind,'exact':{k:v for k,v in exact.items() if k!='signature'},'search_seconds':search,'r28_routes':old,'r29_routes':new,'external':ext,'refused':refused}
    joined={**old,**new};
    for m in ('t','cx','depth'):
        k=lambda r:(r[m],r['cx'],r['t'],r['depth']);o=min(old,key=lambda x:k(old[x]));b=min(joined,key=lambda x:k(joined[x]));e=min(ext,key=lambda x:k(ext[x])) if ext else None
        result[m]={'r28':old[o][m],'r28_route':o,'r29':joined[b][m],'r29_route':b,'external':ext[e][m] if e else None,'external_route':e}
    assert result['t']['r29']==exact['optimal_t']
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--start',type=int,default=0);p.add_argument('--limit',type=int,default=100);a=p.parse_args();rows=[]
    panel=[(n,kind,601813+137*i+1103*n) for n in (4,5,6) for i,kind in enumerate(('dense','sparse','hidden','dense','sparse','hidden','dense','sparse'))]
    for i,(n,kind,seed) in enumerate(panel):
        if i<a.start or i>=a.start+a.limit:continue
        t=time.perf_counter();r=run(n,seed,kind);rows.append(r);a.out.write_text(json.dumps({'scope':'exact diagonal phase grammar; independent full matrices','pyzx':pyzx.__version__,'rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(i,n,kind,r['t'],r['cx'],r['depth'],round(time.perf_counter()-t,2),flush=True)
