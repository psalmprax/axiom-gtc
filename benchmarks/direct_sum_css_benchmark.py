"""Exact 128-data/24-logical direct sum: capacity, decoder and ideal-noise bounds."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
from fractions import Fraction
import numpy as np
from axiom_gtc.direct_sum_css import DirectSumCSSCode,DirectSumCSSSector
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64,TWELVE_TARGET_MASK
from axiom_gtc.native_fused_x7 import NativeFusedPhysicalX7
from axiom_gtc.native_zml32 import NativePackedZML
from axiom_gtc.native_parity_ml import NativeParityMLDecoder
from axiom_gtc.multi_css_sector import MultiCSSSector
from axiom_gtc.css_code_sector import rank,parity

ROOT=Path(__file__).resolve().parents[1]
SEED=261251
CNOT=np.eye(4);CNOT[:,[1,3]]=CNOT[:,[3,1]]

def ry(a):return np.array([[np.cos(a/2),-np.sin(a/2)],[np.sin(a/2),np.cos(a/2)]])
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mask_positions(rng,n,p):return sum(1<<int(i) for i in np.flatnonzero(rng.random(n)<p))
def mask_weight(rng,n,w):return sum(1<<int(i) for i in rng.choice(n,w,replace=False))
def times(fn):
    elapsed=[]
    for _ in range(3):t=time.perf_counter();v=fn();elapsed.append(time.perf_counter()-t)
    return elapsed,v

def dense_gate(v,u,sites):
    """Independent bit-index reference, unlike factor reshaping/transposes."""
    mask=sum(1<<q for q in sites);idx=np.arange(len(v),dtype=np.intp);base=idx[(idx&mask)==0]
    inds=np.array([base|sum(((i>>j)&1)<<q for j,q in enumerate(sites)) for i in range(len(u))])
    out=v.copy();out[inds]=u@v[inds];return out

def run():
    c=parity_twelve_css64();d=DirectSumCSSCode((c,c));rng=np.random.default_rng(SEED)
    cert=ROOT/'benchmarks/data/qec64-parity-next1112.json';receipt=json.loads(cert.read_text());selected=receipt['selected']
    for name in ('sx','sz','lx','lz'):assert tuple(map(int,receipt[name]))==getattr(c,name)
    assert rank(d.sx)==38 and rank(d.sz)==66 and all(not parity(x,z) for x in d.sx for z in d.sz)
    low,high=Fraction(selected['exact_lower']),Fraction(selected['exact_upper'])
    twice=lambda p:2*p-p*p
    interval=lambda a,b:{'exact_lower':str(a),'exact_upper':str(b),'lower':float(a),'upper':float(b)}
    noise={'p_x':.001,'p_z':.0001,'single_block':interval(low,high),'two_blocks_any_failure':interval(twice(low),twice(high)),
           'two_independent_blocks_expected_failed_blocks':interval(2*low,2*high),
           'scope':'Exact composition conditional on pinned single-block certified failure interval and independent block errors/ideal syndromes. Joint failure means any block fails (including decoder abstention); not per-logical error, no physical hardware or noisy gate/extraction claim.'}

    # All 24 logical sites active, each factor one arbitrary complex qubit.
    angles=rng.uniform(-2,2,24);phases=rng.uniform(-2,2,24);query=[int(v) for v in rng.integers(0,1<<24,512)]
    def product():
        q=DirectSumCSSSector(d)
        for i in range(24):q.logical(ry(angles[i]),(i,)).logical(np.diag([1,np.exp(1j*phases[i])]),(i,))
        actual=np.array([q.logical_amplitude(w) for w in query]);return q,actual
    pt,(q,actual)=times(product)
    oracle=np.array([np.prod([np.cos(angles[i]/2) if not w>>i&1 else np.sin(angles[i]/2)*np.exp(1j*phases[i]) for i in range(24)]) for w in query])
    err=float(np.max(abs(actual-oracle)));assert err<1e-14
    product_result={'logical_sites':24,'factors':24,'logical_coefficient_bytes':q.logical_state_bytes,'query_count':len(query),'max_amplitude_error':err,'gate_and_query_seconds':pt,'physical_support':str(q.support),'dense_logical_complex128_bytes':16*(1<<24)}

    # Two independent arbitrary fully populated 12-logical factors.
    states=[rng.normal(size=4096)+1j*rng.normal(size=4096) for _ in range(2)]
    states=[v/np.linalg.norm(v) for v in states]
    local_plans=[(ry(float(rng.normal())),(i%12,)) for i in range(12)]+[(CNOT,(i,(i+1)%12)) for i in range(11)]
    with NativeFusedPhysicalX7(c,TWELVE_TARGET_MASK) as nx,NativePackedZML(c) as nz:
        dec=NativeParityMLDecoder(nx,nz)
        assert nz.failure_units==int(selected['z_units'])
        errors=[([(mask_weight(rng,64,3),mask_weight(rng,64,3)) for _ in range(2)]) for _ in local_plans]
        def expanded():
            s=DirectSumCSSSector(d,(tuple(range(12)),tuple(range(12,24))),states)
            for (u,sites),fault in zip(local_plans,errors):
                for block in (0,1):s.logical(u,tuple(q+12*block for q in sites))
                s.pauli(d.join(tuple(a for a,b in fault)),d.join(tuple(b for a,b in fault)))
                assert s.correct((dec,dec)) is not None
            return s
        def single(block):
            s=MultiCSSSector(c,states[block])
            for (u,sites),fault in zip(local_plans,errors):
                s.logical(u,sites);s.pauli(*fault[block]);assert dec.correct(s) is not None
            return s
        at,s=times(expanded);bt,a=times(lambda:single(0));ct,b=times(lambda:single(1))
        # Global phase can differ by internal factor placement, but exact signed
        # product amplitudes must equal the two independent canonical states.
        actual=np.array([s.logical_amplitude(w) for w in query]);expected=np.array([a.state[w&4095]*b.state[w>>12] for w in query])
        amp_err=float(np.max(abs(actual-expected)));assert amp_err<1e-14
        # Determine physical amplitudes independently using product branch words.
        phys=[]
        for w in query:
            m=0
            for i,l in enumerate(d.lx):
                if w>>i&1:m^=l
            phys.append(m)
        physical_err=max(abs(s.amplitude(m)-a.amplitude(m&((1<<64)-1))*b.amplitude(m>>64)) for m in phys)
        assert physical_err<1e-20
        blocks={'logical_sites':24,'factors':[12,12],'logical_coefficient_bytes':s.logical_state_bytes,'single_block_bytes':a.state.nbytes,'dense_logical_complex128_bytes':16*(1<<24),'local_gates_per_block':len(local_plans),'recovery_rounds':len(errors),'exact_amplitude_queries':len(query),'max_logical_amplitude_error':amp_err,'max_physical_amplitude_error':physical_err,'physical_support':str(s.support),'expanded_seconds':at,'single_block_0_seconds':bt,'single_block_1_seconds':ct,'expanded_vs_sum_single_median':statistics.median(at)/(statistics.median(bt)+statistics.median(ct))}
        # Independently sample actual p_x/p_z over 4096 two-block trials. This
        # finite panel verifies recovery plumbing, not the tiny certified rates.
        iid={'trials':4096,'block_fault_histogram':{},'block_admitted':0,'block_logical_failures':0,'joint_failed':0}
        for _ in range(iid['trials']):
            any_fail=False
            for _ in range(2):
                x,z=mask_positions(rng,64,.001),mask_positions(rng,64,.0001)
                k=f'{x.bit_count()},{z.bit_count()}';iid['block_fault_histogram'][k]=iid['block_fault_histogram'].get(k,0)+1
                rep=dec.representative(c.syndrome(x,z));failed=rep is None
                if rep is not None:
                    iid['block_admitted']+=1;failed=c.logical_masks(x^rep[0],z^rep[1])!=(0,0)
                    assert c.syndrome(x^rep[0],z^rep[1])==(0,0)
                iid['block_logical_failures']+=int(failed);any_fail|=failed
            iid['joint_failed']+=int(any_fail)
        iid['note']='Finite Monte Carlo is not evidence for a 1e-11 probability; exact composition bound governs.'
        payload={'shared_native_x_context_bytes':nx.context_bytes,'shared_native_z_context_bytes':nz.context_bytes}
        # 16 active logical sites across both blocks, cross-block entangling
        # gates and dense independent 16-bit oracle. Full logical state of 24
        # is deliberately not materialized.
        sites=tuple(range(8))+tuple(range(12,20));initial=np.zeros(1<<16,complex);initial[0]=1
        gates=[(ry(float(rng.normal())),(q,)) for q in sites]+[(CNOT,(sites[i],sites[(i+1)%16])) for i in range(16)]+[(np.diag([1,1j]),(sites[4],)),(CNOT,(sites[3],sites[12]))]
        # Fixed inactive bits zero; prepare two full 8-site factors and merge.
        def entangled():
            q=DirectSumCSSSector(d,(sites[:8],sites[8:]))
            for u,ss in gates:q.logical(u,ss)
            return q
        et,q=times(entangled)
        def dense():
            v=initial
            for u,ss in gates:v=dense_gate(v,u,tuple(sites.index(i) for i in ss))
            return v
        dt,v=times(dense)
        assert len(q.factors)==1 and q.factors[0][0]==sites
        e=float(np.max(abs(q.factors[0][1]-v)));assert e<1e-14
        cross_entropy=float(np.linalg.svd(v.reshape(256,256),compute_uv=False)[1]);assert cross_entropy>1e-8
        # Decode real physical faults after cross-block entanglement. Compare
        # up to global phase against the exact clean independent state.
        for _ in range(16):
            f=[(mask_weight(rng,64,3),mask_weight(rng,64,3)) for _ in range(2)]
            q.pauli(d.join(tuple(a for a,b in f)),d.join(tuple(b for a,b in f)));assert q.correct((dec,dec)) is not None
        fidelity=float(abs(np.vdot(v,q.factors[0][1]))**2);assert abs(fidelity-1)<1e-12
        # Undetected logical witness must change logical state.
        q.pauli(d.lx[0],0);assert q.syndrome()==((0,0),(0,0));q.canonicalize()
        undetected=float(abs(np.vdot(v,q.factors[0][1]))**2);assert undetected<.999
        ent={'active_logical_sites':16,'physical_data_sites':128,'gates':len(gates),'logical_coefficient_bytes':q.logical_state_bytes,'max_reference_state_error':e,'cross_block_second_schmidt_coefficient':cross_entropy,'decoded_rounds':16,'decoded_fidelity':fidelity,'undetected_logical_fidelity':undetected,'expanded_seconds':et,'dense_16_reference_seconds':dt,'scope':'Bounded exact 16-active factor, not arbitrary 24-logical state.'}
    paths=['src/axiom_gtc/direct_sum_css.py','benchmarks/direct_sum_css_benchmark.py','src/axiom_gtc/parity_twelve_css64.py','src/axiom_gtc/native_fused_x7.py','src/axiom_gtc/native_zml32.py']
    return {'base':'4e4c4b0','seed':SEED,'source_sha256':{f:digest(ROOT/f) for f in paths},'source_certificate_sha256':digest(cert),'source_APEDP_head':receipt['source_APEDP_head'],
            'geometry':{'data_qubits':d.n,'logical_qubits':d.k,'x_rank':38,'z_rank':66,'basis_support':str(d.basis_support),'code_rate':d.k/d.n,'exact_masks':{k:[str(v) for v in getattr(d,k)] for k in ('sx','sz','lx','lz')}},
            'noise_bounds':noise,'decoder_payload':payload,'product_24':product_result,'two_full_12_factors':blocks,'entangled_16':ent,'iid_panel':iid}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    Path(a.out).write_text(json.dumps(run(),indent=2)+'\n')
