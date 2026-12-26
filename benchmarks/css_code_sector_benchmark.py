"""Matched query-only benchmark and independent bounded sparse-basis validation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import time
import numpy as np
from axiom_gtc.css_code_sector import CSSCode,CSSCodeSector,LowWeightCSSDecoder,CYCLIC64_X,CYCLIC64_Z,CYCLIC64_LX,CYCLIC64_LZ,SOURCE_CYCLIC_COMMIT,SOURCE_CYCLIC_RECEIPT_SHA256,SOURCE_CYCLIC_PROGRAM_SHA256
from axiom_gtc.sparse_quantum import SparseQuantum

ROOT=Path(__file__).resolve().parents[1]
SEED=261226;STATE=(.6,.8j)

def parity(a,b):return (a&b).bit_count()%2

def reference_syndrome(x,z):
    return (sum(parity(x,r)<<j for j,r in enumerate(CYCLIC64_Z)),sum(parity(z,r)<<j for j,r in enumerate(CYCLIC64_X)))

def reference_amplitude(index,x,z):
    word=index^x
    # Direct parity scans; no compact signature table or CSS sector implementation.
    if any(parity(word,r) for r in CYCLIC64_Z):return 0j
    return (-1 if parity(word,z) else 1)*STATE[parity(word,CYCLIC64_LZ)]/math.sqrt(2**19)

def gray_span():
    # Independent Gray-coordinate traversal with one changed generator per word.
    value=0;last=0;yield value
    for k in range(1,1<<len(CYCLIC64_X)):
        g=k^(k>>1);change=g^last;value ^= CYCLIC64_X[change.bit_length()-1];last=g;yield value

def panel():
    rng=random.Random(SEED);out=[]
    for i in range(96):
        if i%2:
            x=rng.getrandbits(64);z=rng.getrandbits(64)
        else:
            x=sum(1<<q for q in rng.sample(range(64),i%9));z=sum(1<<q for q in rng.sample(range(64),i%7))
        indices=[]
        for j in range(128):
            v=CYCLIC64_LX if j%2 else 0
            for g in CYCLIC64_X:
                if rng.randrange(2):v^=g
            if j%4==3:v^=1<<63 # spectator off support
            indices.append(v^x)
        out.append((x,z,indices))
    return out

def timed(f):
    t=time.perf_counter();v=f();return v,time.perf_counter()-t

def reference(data):
    return [(reference_syndrome(x,z),tuple(reference_amplitude(i,x,z) for i in indices)) for x,z,indices in data]

def compact(data):
    code=CSSCode.cyclic64();out=[]
    for x,z,indices in data:
        q=CSSCodeSector(code,STATE).pauli(x,z)
        out.append((q.syndrome(),tuple(q.amplitude(i) for i in indices)))
    return out

def actual_sparse_control():
    code=CSSCode.cyclic64();support=list(gray_span());assert len(set(support))==524288
    # Actual existing backend independently receives the exact Clifford basis branch.
    sparse=SparseQuantum(64,max_support=1_000_000,max_steps=4096)
    sparse._state={i^CYCLIC64_LX:(1,0) for i in support};sparse.h=19
    # Z then X physical gates; compare every signed output, not merely sampled probabilities.
    z=(1<<5)|(1<<19);x=(1<<4)|(1<<63)
    for i in (5,19):sparse.gate('Z',i)
    for i in (4,63):sparse.gate('X',i)
    q=CSSCodeSector(code,STATE).pauli(x,z)
    actual=q.materialize_sparse_basis(1)
    ref,h=sparse.amplitudes();new,h2=actual.amplitudes()
    assert h==h2==19 and ref==new and sum(a*a+b*b for a,b in new.values())==1<<h
    try:q.materialize()
    except ValueError:refused=True
    else:raise AssertionError('combined support cap bypassed')
    return {'exact_sparse_branch_coefficients':len(new),'exact_denominator_exponent':h,'exact_probability_mass':'1','physical_reference_gates':sparse.steps,'signed_entries_matched':len(new),'combined_superposition_support':q.support,'combined_above_cap_refused':refused}

def recovery_panel():
    code=CSSCode.cyclic64();dec=LowWeightCSSDecoder(code);rng=random.Random(SEED+1);count=high=abstain=high_correct=high_logical=0;max_error=0.
    for w in range(9):
        for j in range(20):
            x=z=0
            for i in rng.sample(range(63),w):
                k=rng.randrange(1,4);x|=(k&1)<<i;z|=(k>>1)<<i
            q=CSSCodeSector(code,STATE).pauli(x,z);syn=q.syndrome();assert syn==reference_syndrome(x,z)
            before=(q.x,q.z,q.sign,q.state.copy());rep=dec.representative(syn);got=q.correct(dec)
            if w<=3:
                assert got==syn and rep is not None
                expected=np.array(STATE)*(-1 if parity(rep[1],x) else 1);error=float(np.linalg.norm(q.state-expected));assert error<1e-12;max_error=max(error,max_error);count+=1
            else:
                high+=1
                if got is None:
                    assert (q.x,q.z,q.sign)==before[:3] and np.array_equal(q.state,before[3]);abstain+=1
                else:
                    assert rep is not None and got==syn and reference_syndrome(x^rep[0],z^rep[1])==(0,0)
                    # Classify the residual logical action independently from the compact canonicalizer.
                    flip=parity(x^rep[0],CYCLIC64_LZ);phase=parity(z^rep[1],CYCLIC64_LX)
                    expected=np.array(STATE);expected[1]*=-1 if phase else 1
                    if flip:expected=expected[::-1]
                    expected*=(-1 if parity(rep[1],x) else 1)
                    assert np.linalg.norm(q.state-expected)<1e-12
                    if flip or phase:high_logical+=1
                    else:high_correct+=1
    witnesses=[]
    for x,z in ((code.lx,0),(0,code.lz),(code.lx,code.lz)):
        q=CSSCodeSector(code,STATE).pauli(x,z);assert q.syndrome()==(0,0);assert q.correct(dec)==(0,0)
        v=np.array(STATE);v[1]*=-1 if z else 1
        if x:v=v[::-1]
        assert np.allclose(q.state,v,atol=1e-12) and not np.allclose(q.state,STATE);witnesses.append(True)
    H=np.array([[1,1],[1,-1]],complex)/math.sqrt(2);T=np.diag([1,np.exp(1j*math.pi/4)])
    q=CSSCodeSector(code,STATE);v=np.array(STATE)
    for j in range(256):
        g=H if j%2 else T;q.logical(g);v=g@v
    err=float(np.linalg.norm(v-q.state));assert err<1e-12
    return {'radius':3,'tables':list(dec.table_sizes),'correctable_cases':count,'phase_sensitive_recovery_error':max_error,'higher_weight_cases':high,'higher_weight_abstentions':abstain,'higher_weight_accepted_correct_coset':high_correct,'higher_weight_accepted_residual_logical':high_logical,'zero_syndrome_logical_controls':sum(witnesses),'logical_gate_steps':256,'logical_amplitude_error':err}

def run():
    data=panel();trials=[];max_error=0.
    for j in range(3):
        if j%2==0:ref,t1=timed(lambda:reference(data));got,t2=timed(lambda:compact(data))
        else:got,t2=timed(lambda:compact(data));ref,t1=timed(lambda:reference(data))
        for a,b in zip(ref,got):
            assert a[0]==b[0];err=max(abs(x-y) for x,y in zip(a[1],b[1]));assert err<1e-12;max_error=max(max_error,err)
        trials.append({'reference_seconds':t1,'compact_seconds':t2,'ratio':t1/t2})
    r=statistics.median(t['reference_seconds'] for t in trials);c=statistics.median(t['compact_seconds'] for t in trials)
    return {'source_APEDP_commit':SOURCE_CYCLIC_COMMIT,'source_APEDP_receipt_sha256':SOURCE_CYCLIC_RECEIPT_SHA256,'source_APEDP_program_sha256':SOURCE_CYCLIC_PROGRAM_SHA256,'source_GTC_commit':'6aadd95940ed0076015e7275ef1b95813777793a','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ('src/axiom_gtc/css_code_sector.py','src/axiom_gtc/sparse_quantum.py','benchmarks/css_code_sector_benchmark.py')},'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),'seed':SEED,'allocated_qubits':64,'active_qubits':63,'logical_qubits':1,'x_checks':19,'z_checks':44,'query_panel':{'cases_per_trial':len(data),'queries_per_trial':sum(len(row[2]) for row in data),'trials':trials,'max_absolute_amplitude_error':max_error,'reference_median_seconds':r,'compact_median_seconds':c,'ratio_of_medians':r/c,'scope':'Same packed syndrome pair plus queried complex amplitudes. Both timed paths produce same returned values; compact includes code-table construction and per-case state setup. No full arbitrary physical output; decoder setup/timing excluded.'},'sparse_basis':actual_sparse_control(),'recovery':recovery_panel(),'compact_phase_payload':{'complex_coefficients':2,'complex_bytes':32,'packed_frame_mask_bytes':16,'packed_sign_bytes':1,'shared_signature_table_entries':4096,'code_definition_and_python_overhead_excluded':True},'scope':'Research opt-in ideal CSS affine sectors. No hardware advantage/full arbitrary 64-qubit simulation, no full decoder beyond radius, no frozen v1 comparison because geometry/output workloads differ.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2)+'\n')
