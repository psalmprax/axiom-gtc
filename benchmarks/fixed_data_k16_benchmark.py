"""Exact selected fixed-data 64/16 compact simulation versus frozen 64/12 geometry."""
import argparse,hashlib,itertools,json,statistics,sys,time
from pathlib import Path
import numpy as np
from axiom_gtc.parity_k16_css64 import parity_k16_css64,TARGET_MASK,MASK_RECEIPT_SHA256
from axiom_gtc.parity_twelve_css64 import parity_twelve_css64
from axiom_gtc.multi_css_sector import MultiCSSSector,MultiCSSDecoder
from axiom_gtc.native_css_frame import NativeFrameCSSSector
from axiom_gtc.css_code_sector import rank,parity,SPARSE_CAP

ROOT=Path(__file__).resolve().parents[1]
SEED=261253
CNOT=np.eye(4);CNOT[:,[1,3]]=CNOT[:,[3,1]]

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ry(a):return np.array([[np.cos(a/2),-np.sin(a/2)],[np.sin(a/2),np.cos(a/2)]])
def masks(rng,n,w):return sum(1<<int(i) for i in rng.choice(n,w,replace=False))
def product(rows,word):
    out=0
    for i,r in enumerate(rows):
        if word>>i&1:out^=r
    return out

class GenericBatchDecoder:
    """Adapter ONLY around the generic radius-three Python syndrome decoder."""
    def __init__(self,decoder):self.decoder=decoder;self.code=decoder.code
    def representative_batch(self,sx,sz):
        x=np.zeros(len(sx),np.uint64);z=np.zeros_like(x);valid=np.zeros(len(sx),bool)
        for i,(a,b) in enumerate(zip(sx,sz)):
            rep=self.decoder.representative((int(a),int(b)))
            if rep is not None:x[i],z[i]=rep;valid[i]=True
        return x,z,valid

def run(code,seed):
    rng=np.random.default_rng(seed)
    q=code.k;assert rank(code.sx)==len(code.sx) and rank(code.sz)==len(code.sz)
    t=time.perf_counter();dec=MultiCSSDecoder(code,3,3);setup=time.perf_counter()-t
    # Exhaustive independent parity check of every <=3 physical mask per axis.
    checks=0
    for w in range(4):
        for sites in itertools.combinations(range(code.n),w):
            m=sum(1<<p for p in sites)
            for axis,rows,lrows in ((0,code.sz,code.lz),(1,code.sx,code.lx)):
                sy=sum(parity(m,r)<<i for i,r in enumerate(rows))
                rep=dec.representative((sy,0) if axis==0 else (0,sy))
                assert rep is not None
                r=rep[axis];assert all(not parity(m^r,v) for v in rows+lrows)
                checks+=1
    state=rng.normal(size=1<<q)+1j*rng.normal(size=1<<q);state/=np.linalg.norm(state)
    plans=[(ry(.15+i*.02),(i,)) for i in range(q)]+[(CNOT,(i,(i+1)%q)) for i in range(q)]
    faults=[(masks(rng,64,3),masks(rng,64,3)) for _ in plans]
    def scalar():
        s=MultiCSSSector(code,state)
        for (u,sites),(x,z) in zip(plans,faults):
            s.logical(u,sites);s.pauli(x,z);assert s.correct(dec) is not None
        return s.state.copy()
    def native_frame():
        # This is NOT a native k16 decoder. Native frame supports arbitrary
        # admitted k<=16 geometries, generic Python decoder remains identical.
        with NativeFrameCSSSector(code,1,tuple(range(q)),state[None,:]) as s:
            d=GenericBatchDecoder(dec)
            for (u,sites),(x,z) in zip(plans,faults):
                s.logical(u,sites);s.pauli(np.array([x],np.uint64),np.array([z],np.uint64));assert s.correct(d) is not None
            return s.state[0].copy()
    arms={'generic_scalar':scalar,'native_frame_generic_decoder':native_frame}
    elapsed={a:[] for a in arms};maxerr=0.
    for i in range(3):
        result={}
        for arm in (list(arms) if i%2==0 else list(reversed(arms))):
            t=time.perf_counter();result[arm]=arms[arm]();elapsed[arm].append(time.perf_counter()-t)
        maxerr=max(maxerr,float(np.max(abs(result['generic_scalar']-result['native_frame_generic_decoder']))))
    assert maxerr<1e-14
    s=MultiCSSSector(code,result['generic_scalar']);assert s.support==(1<<len(code.sx))*int(np.count_nonzero(s.state))
    # A direct physical amplitude witness includes known logical branch and
    # stabilizer representative; independently evaluate signed phase.
    x,z=masks(rng,64,5),masks(rng,64,6);s.pauli(x,z);max_amp_error=0.
    for _ in range(512):
        branch=int(rng.integers(1<<q));stabilizer=int(rng.integers(1<<len(code.sx)))
        w=product(code.lx,branch)^product(code.sx,stabilizer)
        v=result['generic_scalar'][branch]*(-1 if parity(w,z) else 1)*2.**(-len(code.sx)/2)
        assert not any(parity(w,r) for r in code.sz)
        assert sum(parity(w,r)<<i for i,r in enumerate(code.lz))==branch
        max_amp_error=max(max_amp_error,abs(s.amplitude(w^x)-v))
    assert max_amp_error<1e-14
    s=MultiCSSSector(code,result['generic_scalar']);ref=s.state.copy();s.pauli(code.lx[-1],0)
    assert s.syndrome()==(0,0);s.canonicalize()
    np.testing.assert_array_equal(s.state,ref[np.arange(len(ref))^(1<<(q-1))])
    infidelity=1-float(abs(np.vdot(ref,s.state))**2);assert infidelity>.9
    try:s.materialize()
    except ValueError:refused=True
    else:refused=False
    assert refused
    # Same process approximate Python dict payload, not RSS. MappingProxyType
    # overhead is small but underlying dict slots measured via shallow copy.
    table_payload=sum(sys.getsizeof(dict(t))+sum(sys.getsizeof(k)+sys.getsizeof(v)+sum(sys.getsizeof(x) for x in v) for k,v in t.items() if v is not None) for t in dec._tables)
    return {'physical_data':64,'logical_qubits':q,'code_rate':q/64,'sx_rank':len(code.sx),'sz_rank':len(code.sz),
            'logical_coefficients':len(state),'logical_coefficient_bytes':state.nbytes,'basis_support':code.basis_support,'physical_support':str(s.support),
            'sparse_cap':SPARSE_CAP,'materialization_refused':refused,'radius3_axis_exhaustive_checks':checks,'decoder_setup_seconds':setup,'decoder_table_entries':[len(t) for t in dec._tables],
            'approx_python_decoder_payload_bytes':table_payload,'logical_gates':len(plans),'conditioned_X3_Z3_recovery_rounds':len(faults),
            'seconds':elapsed,'native_frame_speedup':statistics.median(elapsed['generic_scalar'])/statistics.median(elapsed['native_frame_generic_decoder']),
            'max_state_error_vs_independent_frame':maxerr,'physical_amplitude_queries':512,'max_amplitude_error':float(max_amp_error),'undetected_logical_infidelity':infidelity}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    maskfile=ROOT/'benchmarks/data/qec64-k16-selected-masks.json';assert digest(maskfile)==MASK_RECEIPT_SHA256
    paths=['src/axiom_gtc/parity_k16_css64.py','src/axiom_gtc/multi_css_sector.py','src/axiom_gtc/native_css_frame.py','benchmarks/fixed_data_k16_benchmark.py','src/axiom_gtc/parity_twelve_css64.py']
    r={'base':'506dc2f3d60a0d45239c085bbf1451cd0a20faa7','seed':SEED,'mask':str(TARGET_MASK),
       'mask_receipt_sha256':digest(maskfile),'source_sha256':{f:digest(ROOT/f) for f in paths},
       'scope':'Actual independently checked 64/16 masks and fixed T12 comparison, generic radius-three syndrome decoder for both arms. Native frame uses existing arbitrary admitted k<=16 ABI, NOT X7/Z4 decoder. Full abstract logical states, conditioned X3/Z3 data faults, no physical noisy extraction or independent failure bound for this generic decoder. Each workload rotates every logical site, so T12 vs k16 wall times are capacity scaling, not same-work speedup.',
       't12':run(parity_twelve_css64(),SEED),'k16':run(parity_k16_css64(),SEED)}
    Path(a.out).write_text(json.dumps(r,indent=2)+'\n')
