"""Fresh connected dense hidden-phase circuits, exact rank lower bounds,
strong R29 baseline under its scope and independent PyZX when practical.
The planted generating directions are never passed to the optimizer.
"""
import argparse,collections,json,random,signal,time,statistics
from pathlib import Path
import numpy as np
import pyzx
from qiskit import qasm2
from axiom_gtc.intrinsic_phase_rank import intrinsic_phase_synthesis,fast_phase_certificate,_basis,Coordinates,phase_moments,stream_phase_signature
from axiom_gtc.affine_phase_network import phase_signature,synthesize_affine_phase,_terminal_best
from axiom_gtc.modular_phase_geometry import modular_phase_options,modular_phase_candidates,phase_congruence,factorized_exact_t,_split
from axiom_gtc.continuous_heisenberg import PhaseAngle as A
from axiom_gtc.pauli_subspace_compiler import diagonal_walk
from axiom_gtc.reconciled_full_unitary import _proxy
from benchmark_modular_t_r29 import ct,score
from benchmark_wide_factor_t_r29 import concrete_rows,basis_action


def basis(n,r,rr):
    out=[]
    while len(out)<r:
        v=rr.getrandbits(n)
        if v and len(_basis(out+[v]))>len(out):out.append(v)
    return out

def mask_from(coord,b):
    x=0
    for i,v in enumerate(b):
        if coord>>i&1:x^=v
    return x

def generate(n,r,kind,seed):
    rr=random.Random(seed);b=basis(n,r,rr);d={}
    if kind=='coset':
        for m in range(1,1<<r):d[mask_from(m,b)]=rr.randrange(8)
    elif kind=='refusal':
        for m in b:d[m]=1
        for m in (b[0]^b[1],b[2]^b[3],b[4]^b[5]):d[m]=1
    else:
        for m in b:d[m]=rr.choice((1,3,5,7))
        if kind=='plus_one':d[b[0]^b[1]^b[2]]=rr.choice((1,3,5,7))
        # Dense hidden 4D identities in overlapping latent affine coordinates.
        for _ in range(max(4,min(r*2,48))):
            c=basis(r,4,rr);span=[0]
            for v in c:span += [j^v for j in span]
            delta=rr.choice((1,7))
            for m in span[1:]:
                k=mask_from(m,b);d[k]=(d.get(k,0)+delta)%8
    # Even physical phases outside latent subspace deliberately retained.
    for _ in range(min(n//4,8)):
        i,j=rr.sample(range(n),2);m=(1<<i)|(1<<j);d[m]=(d.get(m,0)+2)%8
    d={m:k for m,k in d.items() if k};p=tuple(('R',0,m,A.pi(k,4)) for m,k in sorted(d.items()))
    terminal=tuple(('CX',*rr.sample(range(n),2)) for _ in range(min(n//3,24)))+tuple(('X',i) for i in range(0,n,31))
    return d,p,terminal,b

def native_rows(p):
    rows=[]
    for op,*w in p:
        if op=='R':
            x,z,a=w;assert not x;k,res=_split(a);assert res==A();rows.append(('phase_mask',z,k))
        else:rows.append((op.lower(),*w))
    return rows

def direct_action(rows,x):
    k=0
    for op,*w in rows:
        if op=='phase_mask':k+=w[1]*((x&w[0]).bit_count()&1)
        elif op=='cx':x^=((x>>w[0])&1)<<w[1]
        elif op=='x':x^=1<<w[0]
        elif op=='swap':
            c,t=w
            if ((x>>c)^(x>>t))&1:x^=(1<<c)|(1<<t)
        elif op in ('s','sdg','z'):k+=({'s':2,'sdg':-2,'z':4}[op])*((x>>w[0])&1)
        elif op=='cz':k+=4*int(all(x>>i&1 for i in w))
        else:raise ValueError(op)
    return x,k%8

def timeout(seconds):
    signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError(f'{seconds}s budget')));signal.alarm(seconds)

def measured_score(n,p):
    # Same native Clifford+T expansion/accounting as benchmark_modular_t_r29
    # without constructing a huge Qiskit object for wide routes.
    ready=[0]*n;t=cx=gates=0
    def emit(op,ws):
        nonlocal t,cx,gates
        level=1+max(ready[i] for i in ws)
        for i in ws:ready[i]=level
        gates+=1;t+=op in ('t','tdg');cx+=op=='cx'
    for op,*w in p:
        if op=='R':
            x,z,a=w;assert not x;k,res=_split(a);assert res==A();bits=[i for i in range(n) if z>>i&1]
            if not bits:continue
            target=bits[-1]
            for i in bits[:-1]:emit('cx',(i,target))
            for gate in {0:(),1:('t',),2:('s',),3:('s','t'),4:('z',),5:('z','t'),6:('sdg',),7:('tdg',)}[k]:emit(gate,(target,))
            for i in reversed(bits[:-1]):emit('cx',(i,target))
        elif op=='CZ':emit('h',(w[1],));emit('cx',w);emit('h',(w[1],))
        elif op=='SWAP':emit('cx',w);emit('cx',tuple(reversed(w)));emit('cx',w)
        else:emit(op.lower(),w)
    return {'t':int(t),'cx':int(cx),'depth':max(ready,default=0),'gates':gates}


def batched_action(n,rows,inputs):
    # Independent concrete bit-state evaluation, bit-sliced across test inputs.
    # This is NOT a symbolic equivalence proof; the bit-plane moment certificate
    # is separately checked. It keeps thousands of wide input checks cheap.
    allbits=(1<<len(inputs))-1
    bits=[sum(1<<j for j,x in enumerate(inputs) if x>>i&1) for i in range(n)];phase=[0,0,0]
    def add(mask,k):
        carry=0
        for i,old in enumerate(phase):
            cur=mask if k>>i&1 else 0;phase[i]=old^cur^carry;carry=(old&cur)|(old&carry)|(cur&carry)
    for op,*w in rows:
        if op=='phase_mask':
            v=0;m=w[0]
            while m:
                lo=m&-m;m^=lo;v^=bits[lo.bit_length()-1]
            add(v,w[1]%8)
        elif op=='cx':bits[w[1]]^=bits[w[0]]
        elif op=='x':bits[w[0]]^=allbits
        elif op=='swap':bits[w[0]],bits[w[1]]=bits[w[1]],bits[w[0]]
        elif op in ('s','sdg','z'):add(bits[w[0]],{'s':2,'sdg':6,'z':4}[op])
        elif op=='cz':add(bits[w[0]]&bits[w[1]],4)
        else:raise ValueError(op)
    return tuple(bits),tuple(phase)

def evaluate(n,r,kind,seed,external=False):
    d,p,terminal,b=generate(n,r,kind,seed);orig=p+terminal;sig=stream_phase_signature(n,orig);t=time.perf_counter();new=intrinsic_phase_synthesis(n,orig,peel_cap=128);secs=time.perf_counter()-t
    # Independent concrete input/phase replay, not the same moment verifier.
    rr=random.Random(seed+1);inputs=[0,(1<<n)-1]+[1<<i for i in range(n)]+[rr.getrandbits(n) for _ in range(200)]
    if n<=8:inputs+=list(range(1<<n))
    a=native_rows(orig);target=batched_action(n,a,inputs);target_scalar=[direct_action(a,v) for v in inputs] if n<=128 else None
    result={'wires':n,'latent_rank_requested':r,'kind':kind,'seed':seed,'input_checks_per_route':len(inputs),'input_phase_terms':len(d),'intrinsic':{k:v for k,v in new.items() if k not in ('options','basis','physical_support')},'synthesis_seconds':secs,'r29':{},'r30':{},'external':{},'refused':[]}
    def add(key,p,ret):
        a=native_rows(p);assert batched_action(n,a,inputs)==target,(n,key);ret[key]=measured_score(n,p)
    # R29 control: earlier parity walk plus exact original terminal;
    # R29 modular full-block/factor options within their supported budgets.
    add('R23_diagonal_walk',diagonal_walk(p)+terminal,result['r29']);add('literal',orig,result['r29'])
    # Baseline R29 can factor only disjoint supports; dense latent basis is
    # connected in the physical register. Try its actual algorithm, but cap
    # wide heuristic cost to avoid spending an unbounded comparator budget.
    if n<=64 and len(d)<=256:
        try:
            timeout(8)
            for k,v in synthesize_affine_phase(n,orig,exact_cap=0)['options'].items():add('R28_'+k,v,result['r29'])
            for k,v in modular_phase_options(n,orig,move_cap=20000).items():add('R29_'+k,v['program'],result['r29'])
        except TimeoutError as e:result['refused'].append({'route':'R29_full_heuristic','reason':str(e)})
        finally:signal.alarm(0)
    else:result['refused'].append({'route':'R29_full_heuristic','reason':'outside full-block scope; earlier diagonal walk remains control'})
    if new['admitted']:
        for k,v in new['options'].items():add(k,v,result['r30'])
        if n<=8:
            from qiskit.quantum_info import Operator
            a=Operator(ct(n,orig)).data
            for k,v in new['options'].items():
                z=Operator(ct(n,v)).data;phase=np.vdot(a,z)/len(a);err=float(np.max(np.abs(z-phase*a)));assert err<1e-8;result['r30'][k]['matrix_error']=err
    if external:
        try:
            timeout(15);q=ct(n,diagonal_walk(p)+terminal);z=pyzx.Circuit.from_qasm(qasm2.dumps(q));z=pyzx.optimize.phase_block_optimize(z).to_basic_gates();q=qasm2.loads(z.to_qasm());a=concrete_rows(q);assert [basis_action(a,v) for v in inputs]==target_scalar;result['external']['pyzx_phase_block']=score(q)
        except Exception as e:result['refused'].append({'route':'pyzx_phase_block','reason':type(e).__name__+': '+str(e)[:200]})
        finally:signal.alarm(0)
    metrics={}
    for m in ('t','cx','depth'):
        old=min(result['r29'].values(),key=lambda z:z[m]);c=min([*result['r29'].values(),*result['r30'].values()],key=lambda z:z[m]);e=min(result['external'].values(),key=lambda z:z[m]) if result['external'] else None
        metrics[m]={'R29':old[m],'R30':c[m],'R30_intrinsic':min((x[m] for x in result['r30'].values()),default=None),'external':e[m] if e else None}
    result['metrics']=metrics
    if new['admitted']:assert metrics['t']['R30_intrinsic']==new['optimal_t']
    return result
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int,default=99);a=ap.parse_args();rows=[]
    panel=[(8,4,'tight',True),(8,5,'coset',True),(12,6,'coset',True),(16,8,'tight',True),(16,8,'plus_one',True),(32,6,'coset',True),(32,16,'tight',True),(32,12,'plus_one',True),(64,6,'coset',True),(64,24,'tight',True),(64,12,'plus_one',False),(128,6,'coset',False),(128,32,'tight',True),(128,16,'plus_one',False),(256,64,'tight',False),(256,20,'plus_one',False),(12,8,'refusal',True),(32,12,'refusal',False)]
    for i,(n,r,kind,ext) in enumerate(panel):
        if i<a.start or i>=a.start+a.limit:continue
        t=time.perf_counter();x=evaluate(n,r,kind,123871+139*i,ext);rows.append(x);a.out.write_text(json.dumps({'scope':'exact physical parity grammar; all-to-all logical gates; independent concrete input/phase replay','rows':rows},separators=(',',':'),allow_nan=False)+'\n');print(i,n,r,kind,x['intrinsic'],x['metrics'],x['refused'],round(time.perf_counter()-t,2),flush=True)
