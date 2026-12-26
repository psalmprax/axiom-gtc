"""Matched query-output CPU benchmark against existing scalar CSSCodeSector."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import time
import numpy as np
from axiom_gtc.css_code_sector import CSSCodeSector,LowWeightCSSDecoder
from axiom_gtc.root_css64 import RootCSS64Batch,root64_code,root64_sector,SOURCE_ROOT_APEDP_COMMIT,SOURCE_ROOT_FAMILY_SHA256,SOURCE_ROOT_TIGHTENING_SHA256

ROOT=Path(__file__).resolve().parents[1]
SEED=261226

def panel():
    rng=random.Random(SEED);code=root64_code();x=[];z=[];sign=[];states=[];queries=[]
    for i in range(96):
        if i%2:a,b=rng.getrandbits(64),rng.getrandbits(64)
        else:a=sum(1<<q for q in rng.sample(range(64),i%9));b=sum(1<<q for q in rng.sample(range(64),i%7))
        s=complex(rng.uniform(-1,1),rng.uniform(-1,1));t=complex(rng.uniform(-1,1),rng.uniform(-1,1));v=np.array([s,t],np.complex128);v/=np.linalg.norm(v)
        x.append(a);z.append(b);sign.append(-1 if i%3==0 else 1);states.append(v)
        indices=[]
        for j in range(128):
            v=code.lx if j%2 else 0
            for g in code.sx:
                if rng.randrange(2):v^=g
            if j%4==3:v^=1<<63
            indices.append(v^a)
        queries.append(indices)
    return (np.array(x,np.uint64),np.array(z,np.uint64),np.array(sign,np.int8),np.array(states,np.complex128),np.array(queries,np.uint64))

def scalar(data):
    x,z,sign,logical,indices=data;code=root64_code();syndromes=[];outputs=[]
    for i in range(len(x)):
        q=CSSCodeSector(code,logical[i]).pauli(int(x[i]),int(z[i]))
        # Same already-specified frame sign as the batch input; no extra gates timed.
        q.sign=int(sign[i])
        syndromes.append(q.syndrome());outputs.append([q.amplitude(int(j)) for j in indices[i]])
    return np.array(syndromes,np.uint64),np.array(outputs,np.complex128)

def batched(data):
    x,z,sign,logical,indices=data;batch=RootCSS64Batch()
    return batch.syndrome_pairs(x,z),batch.amplitude_queries(x,z,sign,logical,indices)

def timed(f):
    t=time.perf_counter();v=f();return v,time.perf_counter()-t

def run():
    data=panel();trials=[];error=0.
    for i in range(3):
        if i%2:fast,b=timed(lambda:batched(data));ref,a=timed(lambda:scalar(data))
        else:ref,a=timed(lambda:scalar(data));fast,b=timed(lambda:batched(data))
        np.testing.assert_array_equal(ref[0],fast[0]);e=float(np.max(np.abs(ref[1]-fast[1])));assert e<1e-12;error=max(error,e)
        trials.append({'scalar_seconds':a,'batched_seconds':b,'ratio':a/b})
    q=root64_sector((.6,.8j));refusals=0
    for action in (lambda:q.materialize_sparse_basis(0),lambda:q.materialize_sparse_basis(1),lambda:q.materialize(),lambda:q.materialize(max_support=16_777_216)):
        try:action()
        except ValueError:refusals+=1
        else:raise AssertionError('unsupported physical state materialized')
    # Verify correctable samples, conservative abstention and undetectable logicals on actual generic sector.
    code=q.code;decoder=LowWeightCSSDecoder(code);rng=random.Random(SEED+1);low=high=abstain=admitted_correct=admitted_logical=0
    for w in range(9):
        for _ in range(20):
            x=z=0
            for site in rng.sample(range(64),w):
                k=rng.randrange(1,4);x|=(k&1)<<site;z|=(k>>1)<<site
            s=CSSCodeSector(code,(.6,.8j)).pauli(x,z);v=s.syndrome();rep=decoder.representative(v);got=s.correct(decoder)
            if w<=3:assert got==v and rep is not None;low+=1
            else:high+=1
            if got is None:
                assert w>3 and (s.x,s.z)==(x,z);abstain+=1;continue
            assert rep is not None and got==v
            a=(x^rep[0])&code.lz;b=(z^rep[1])&code.lx;flip=a.bit_count()%2;phase=b.bit_count()%2
            expected=np.array([.6,.8j]);expected[1]*=-1 if phase else 1
            if flip:expected=expected[::-1]
            expected*=(-1 if (rep[1]&x).bit_count()%2 else 1)
            np.testing.assert_allclose(s.state,expected,rtol=0,atol=1e-12)
            if w<=3:assert not flip and not phase
            elif flip or phase:admitted_logical+=1
            else:admitted_correct+=1
    witnesses=0
    for x,z in [(code.lx,0),(0,code.lz),(code.lx,code.lz)]:
        q=CSSCodeSector(code,(.6,.8j)).pauli(x,z);assert q.syndrome()==(0,0);assert q.correct(decoder)==(0,0);assert not np.allclose(q.state,[.6,.8j]);witnesses+=1
    a=statistics.median(t['scalar_seconds'] for t in trials);b=statistics.median(t['batched_seconds'] for t in trials)
    files=['src/axiom_gtc/root_css64.py','src/axiom_gtc/css_code_sector.py','benchmarks/root_css64_batch_benchmark.py']
    return {'source_APEDP_commit':SOURCE_ROOT_APEDP_COMMIT,'source_APEDP_family_sha256':SOURCE_ROOT_FAMILY_SHA256,'source_APEDP_tightening_sha256':SOURCE_ROOT_TIGHTENING_SHA256,'source_GTC_commit':'fc92e33e0c4e0645009e5d03c9249d63c7413e76','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(),'seed':SEED,'allocated_q':64,'active_q':63,'logical_q':1,'x_checks':len(code.sx),'z_checks':len(code.sz),'single_branch_support':code.basis_support,'combined_support':2*code.basis_support,'unchanged_sparse_cap':1000000,'materialization_refusals':refusals,'matched_syndrome_pairs_per_trial':len(data[0]),'matched_amplitude_queries_per_trial':data[4].size,'max_abs_error':error,'trials':trials,'scalar_median_seconds':a,'batched_median_seconds':b,'ratio_of_medians':a/b,'decoder_validation':{'radius':3,'low_weight_cases':low,'higher_weight_cases':high,'higher_weight_abstentions':abstain,'higher_weight_admitted_correct_coset':admitted_correct,'higher_weight_admitted_residual_logical':admitted_logical,'undetected_logical_witnesses':witnesses},'scope':'Matched scalar CSSCodeSector vs bounded NumPy batched syndrome and amplitude query outputs on same root geometry, including code setup and output allocation; no full materialization or decoder latency, no comparison to different geometry or hardware improvement.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(),indent=2)+'\n')
