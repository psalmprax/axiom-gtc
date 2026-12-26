"""Matched CPU comparison of actual routed MPS vs code-aware virtual execution."""
import argparse,copy,json,math,platform,random,statistics,time
from pathlib import Path
from fractions import Fraction
import numpy as np
from axiom_gtc.mps import MatrixProductState
from axiom_gtc.qec_code_sector import CodeSector,WINNER_BLOCKS,SOURCE_QEC_HEAD

H=np.array([[1,1],[1,-1]],complex)/math.sqrt(2);X=np.array([[0,1],[1,0]],complex);Z=np.diag([1,-1]).astype(complex);T=np.diag([1,np.exp(1j*math.pi/4)]).astype(complex);S=np.diag([1,1j]).astype(complex)
CX=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],complex)
ATOL=2e-9

def blocks(lengths):
    start=0;out=[]
    for m in lengths:out.append(list(range(start,start+m)));start+=m
    return out

def routed_encode(state,lengths=WINNER_BLOCKS,chain=True):
    """Independent gate construction: arbitrary input followed by logical cat encoder."""
    a,b=state;u=np.array([[a,-b.conjugate()],[b,a.conjugate()]],complex)
    m=MatrixProductState(sum(lengths),max_bond=4,max_steps=4096);m.one(0,u)
    roots=[x[0] for x in blocks(lengths)]
    for i,r in enumerate(roots[1:]):m.distant_two(roots[i] if chain else 0,r,CX)
    for block in blocks(lengths):
        m.one(block[0],H)
        for q in block[:-1]:m.two(q,CX)
    return m

def overlap(a,b):
    e=np.ones((1,1),complex)
    for x,y in zip(a._cores,b._cores):e=np.einsum('ab,asr,bst->rt',e,x.conj(),y,optimize=True)
    return complex(e[0,0])

def compare(a,b):
    aa=a.norm_squared();bb=b.norm_squared();ov=overlap(a,b)
    # Check phase-sensitive inner product of independently prepared normalized states.
    return max(abs(aa-1),abs(bb-1),abs(ov-1))

def actual_syndrome(m,lengths):
    out=[];outer=[];bs=blocks(lengths)
    for b in bs:
        for i,j in zip(b,b[1:]):
            a=m.expectation_product({i:Z,j:Z});assert abs(abs(a.real)-1)<ATOL and abs(a.imag)<ATOL;out.append(int(a.real<0))
    for a,b in zip(bs,bs[1:]):
        v=m.expectation_product({i:X for i in a+b});assert abs(abs(v.real)-1)<ATOL and abs(v.imag)<ATOL;outer.append(int(v.real<0))
    return tuple(out),tuple(outer)

def reference_correction(lengths,syndrome):
    """Separate exact rational recovery of representatives; not CodeSector decoder."""
    s,t=syndrome;cursor=0;x=z=0;bs=blocks(lengths)
    for block in bs:
        parity=0;mask=0
        for i,q in enumerate(block):
            if i:parity^=s[cursor];cursor+=1
            if parity:mask|=1<<q
        if mask.bit_count()>len(block)/2:mask^=sum(1<<q for q in block)
        x|=mask
    def parity_mask(seed):
        p=[seed]
        for v in t:p.append(p[-1]^v)
        prob=Fraction(1);out=0
        for b,v in zip(bs,p):
            q=(1-(1-2*Fraction(1,10000))**len(b))/2;prob*=q if v else 1-q
            if v:out|=1<<b[0]
        return prob,out
    p0,z0=parity_mask(0);p1,z1=parity_mask(1);z=z1 if p1>p0 else z0
    return x,z

def apply_mps(m,x,z):
    # X^x Z^z (rightmost Z applied first).
    for q in range(m.n):
        if z>>q&1:m.one(q,Z)
        if x>>q&1:m.one(q,X)
    return m

def timed(f):
    t=time.perf_counter();v=f();return v,time.perf_counter()-t

def state_inputs():
    rng=np.random.default_rng(261226);out=[np.array([1,0],complex),np.array([0,1],complex),np.array([1,1j],complex)/math.sqrt(2)]
    for _ in range(6):
        v=rng.normal(size=2)+1j*rng.normal(size=2);out.append(v/np.linalg.norm(v))
    return out

def prep_panel():
    rows=[]
    for i,v in enumerate(state_inputs()):
        old,t1=timed(lambda:routed_encode(v,chain=False));chain,t2=timed(lambda:routed_encode(v,chain=True));new,t3=timed(lambda:CodeSector(v).materialize())
        error1=compare(old,new);error2=compare(chain,new);assert max(error1,error2)<ATOL
        rows.append({'input':i,'star_seconds':t1,'chain_seconds':t2,'direct_seconds':t3,'star_steps':old.steps,'chain_steps':chain.steps,
         'star_coefficients':old.stored_amplitudes,'chain_coefficients':chain.stored_amplitudes,'direct_coefficients':new.stored_amplitudes,
         'phase_sensitive_overlap_error_star':error1,'phase_sensitive_overlap_error_chain':error2})
    med=lambda key:statistics.median(r[key] for r in rows)
    return {'rows':rows,'median_star_seconds':med('star_seconds'),'median_chain_seconds':med('chain_seconds'),'median_direct_seconds':med('direct_seconds'),
      'speedup_vs_star':med('star_seconds')/med('direct_seconds'),'speedup_vs_chain':med('chain_seconds')/med('direct_seconds')}

def qec_panel():
    state=state_inputs()[-1];ps=random.Random(606)
    events=[]
    for j in range(24):
        x=z=0
        for q in ps.sample(range(64),j%4):
            e=ps.randrange(1,4);x|=(e&1)<<q;z|=((e>>1)&1)<<q
        events.append((x,z))
    # Insert syndrome-invisible logical witnesses. Recovery must not falsely erase them.
    events[8]=( (1<<9)-1,0 );events[17]=(0,sum(1<<b[0] for b in blocks(WINNER_BLOCKS)))
    base,setup_reference=timed(lambda:routed_encode(state,chain=True))
    compact,setup_compact=timed(lambda:CodeSector(state))
    rt=[];ct=[];errors=[];matched=0
    for i,(x,z) in enumerate(events):
        t=time.perf_counter();apply_mps(base,x,z);s=actual_syndrome(base,WINNER_BLOCKS);u,v=reference_correction(WINNER_BLOCKS,s);apply_mps(base,u,v);rt.append(time.perf_counter()-t)
        t=time.perf_counter();compact.pauli(x,z);s2=compact.correct();ct.append(time.perf_counter()-t);assert s==s2;matched+=1
        check=compact.materialize();err=compare(base,check);errors.append(err);assert err<ATOL
    final,materialization=timed(compact.materialize);assert compare(base,final)<ATOL
    return {'events':len(events),'synthetic_logical_error_controls':2,'syndromes_matched':matched,'max_phase_sensitive_overlap_error':max(errors),
     'reference_setup_seconds':setup_reference,'compact_setup_seconds':setup_compact,'reference_round_seconds':sum(rt),'compact_round_seconds':sum(ct),
     'final_materialization_seconds':materialization,'reference_end_to_end_seconds':setup_reference+sum(rt),
     'compact_end_to_end_seconds':setup_compact+sum(ct)+materialization,
     'speedup_rounds_only':sum(rt)/sum(ct),'speedup_end_to_end_with_final_mps':(setup_reference+sum(rt))/(setup_compact+sum(ct)+materialization),
     'reference_coefficients':base.stored_amplitudes,'compact_logical_coefficients':int(compact.state.size),'compact_amplitude_bytes':int(compact.state.nbytes),
     'packed_frame_mask_bytes':16,'frame_sign_bytes_if_packed':1,'final_direct_MPS_coefficients':final.stored_amplitudes}

def logical_panel():
    rng=random.Random(261226);v=state_inputs()[-1];q=CodeSector(v);u=v.copy()
    for _ in range(256):
        a=rng.choice([H,X,Z,S,T]);q.logical(a);u=a@u
    err=float(np.linalg.norm(q.state-u));ref=routed_encode(u);m=q.materialize();oe=compare(ref,m)
    assert max(err,oe)<ATOL
    return {'abstract_logical_steps':256,'independent_amplitude_error':err,'final_phase_sensitive_overlap_error':oe}

def run(repeats=3):
    if type(repeats) is not int or not 1<=repeats<=5:raise ValueError('repeat budget')
    preps=[];trajectories=[]
    for i in range(repeats):
        preps.append(prep_panel());trajectories.append(qec_panel())
        print('repeat',i+1,'prep-chain-speedup',preps[-1]['speedup_vs_chain'],'trajectory-speedup',trajectories[-1]['speedup_end_to_end_with_final_mps'],flush=True)
    med=lambda values:statistics.median(values)
    timings={'prep_median_chain_seconds':med(x['median_chain_seconds'] for x in preps),
        'prep_median_direct_seconds':med(x['median_direct_seconds'] for x in preps),
        'prep_chain_speedup_per_trial':[x['speedup_vs_chain'] for x in preps],
        'trajectory_reference_median_seconds':med(x['reference_end_to_end_seconds'] for x in trajectories),
        'trajectory_compact_median_seconds':med(x['compact_end_to_end_seconds'] for x in trajectories),
        'trajectory_speedup_per_trial':[x['speedup_end_to_end_with_final_mps'] for x in trajectories]}
    timings['prep_ratio_of_medians']=timings['prep_median_chain_seconds']/timings['prep_median_direct_seconds']
    timings['trajectory_ratio_of_medians']=timings['trajectory_reference_median_seconds']/timings['trajectory_compact_median_seconds']
    return {'source_qec_commit':SOURCE_QEC_HEAD,'source_existing_GTC_commit':'a52430383baaf447fddb3c5de8d7a8bf6d11657c','python':platform.python_version(),'numpy':np.__version__,
      'blocks':list(WINNER_BLOCKS),'physical_data_qubits':64,'logical_qubits':1,'repeats':repeats,'matched_prep':preps[0],'matched_qec_rounds':trajectories[0],
      'repeat_trials':{'preparation':preps,'trajectories':trajectories},'timing_summary':timings,'logical_gate_panel':logical_panel(),
      'scope':'Opt-in code sector, ideal Pauli errors/syndromes and abstract logical operations. CPU timing includes state setup and final MPS output for matched trajectory; reference actual routed encoder and 63 MPS observables per round. Excludes comparison/diagnostic materialization per round equally. Repeats use identical seeded panel; not independent scientific cases. No arbitrary physical gates, general 64-qubit speed, hardware threshold or physical advantage.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--repeats',type=int,default=3);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.repeats),indent=2)+'\n')
