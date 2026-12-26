"""Cross-check AXIOM-GTC's existing virtual quantum engines with dense and analytic oracles.

No physical quantum hardware, timing or quantum-advantage claim. Sparse Gaussian
amplitudes support a Clifford subset; MPS supports general one-/two-site unitaries
within a numerical bond budget. A truncated result must not be accepted as exact.
"""
import json, math, platform, random, time
from pathlib import Path
import numpy as np
from axiom_gtc.sparse_quantum import SparseQuantum
from axiom_gtc.mps import MatrixProductState

H=np.array([[1,1],[1,-1]],dtype=complex)/math.sqrt(2)
X=np.array([[0,1],[1,0]],dtype=complex)
Y=np.array([[0,-1j],[1j,0]],dtype=complex)
Z=np.diag([1,-1]).astype(complex)
S=np.diag([1,1j]).astype(complex)
T=np.diag([1,np.exp(1j*math.pi/4)]).astype(complex)
CX=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],dtype=complex)
SWAP=np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]],dtype=complex)
GATES={'H':H,'X':X,'Z':Z,'S':S,'T':T,'CX':CX,'SWAP':SWAP}
ATOL=2e-10

def dense(n,circuit):
    """Independent bit-index statevector oracle (MSB site convention)."""
    if not 1<=n<=16:raise ValueError('dense reference cap')
    state=np.zeros(1<<n,complex);state[0]=1
    ix=np.arange(1<<n,dtype=np.int64)
    for op,*sites in circuit:
        g=GATES[op];masks=[1<<(n-1-i) for i in sites];mask=sum(masks)
        out=np.zeros_like(state)
        col=sum((ix&m!=0).astype(np.int64)<<(len(sites)-1-k) for k,m in enumerate(masks))
        for row in range(len(g)):
            target=(ix&~mask)|sum(m for k,m in enumerate(masks) if row>>(len(sites)-1-k)&1)
            np.add.at(out,target,g[row,col]*state)
        state=out
    return state

def mps(n,circuit,bond):
    state=MatrixProductState(n,max_bond=bond,max_steps=4096)
    for op,*sites in circuit:
        if len(sites)==1:state.one(sites[0],GATES[op])
        elif sites[1]==sites[0]+1: state.two(sites[0],GATES[op])
        else:state.distant_two(*sites,GATES[op])
    return state

def sparse(n,circuit,max_support=65536):
    state=SparseQuantum(n,max_support=max_support,max_steps=4096)
    for op,*sites in circuit:state.gate('CNOT' if op=='CX' else op,*sites)
    return state

def sparse_vector(state):
    data,h=state.amplitudes();n=state.qubits
    if n>16:raise ValueError('dense output cap')
    v=np.zeros(1<<n,complex)
    for index,(a,b) in data.items():
        v[int(f'{index:0{n}b}'[::-1],2)]=complex(a,b)/math.sqrt(2)**h
    return v

def compare(n,circuit,*,bond=128,with_sparse=False):
    ref=dense(n,circuit);m=mps(n,circuit,bond);v=m.statevector()
    err=float(np.linalg.norm(v-ref));fidelity=float(abs(np.vdot(ref,v))**2)
    result={'n':n,'gates':len(circuit),'mps_steps_including_routing':m.steps,'mps_max_bond':m.max_actual_bond,
      'mps_stored_complex_coefficients':m.stored_amplitudes,'mps_norm_squared':m.norm_squared(),
      'mps_discarded_norm_estimate':m.discarded_norm_sum,'mps_l2_error':err,'mps_reference_overlap_squared':fidelity,
      'mps_admitted':err<=ATOL and m.discarded_norm_sum<=ATOL and abs(m.norm_squared()-1)<=ATOL}
    if with_sparse:
        s=sparse(n,circuit);result.update(sparse_support=s.support,sparse_l2_error=float(np.linalg.norm(sparse_vector(s)-ref)),
            sparse_exact_probability_mass=str(sum(s.probabilities().values())))
    return result

def random_panel():
    rng=random.Random(261226);out=[]
    for n in (3,6,9,12):
        for i in range(8):
            nonclifford=i>=4;c=[]
            for j in range(24):
                if rng.randrange(3)==0:
                    a,b=sorted(rng.sample(range(n),2));c.append(('CX',a,b))
                else:c.append((rng.choice(['H','S','X','Z']+(['T'] if nonclifford else [])),rng.randrange(n)))
            # Force an actual non-Clifford gate into designated arms.
            if nonclifford:c.append(('T',i%n))
            out.append({'seed_panel':i,'nonclifford':nonclifford,**compare(n,c,with_sparse=not nonclifford)})
    return out

def large_families():
    n=64;ghz=[('H',0)]+[('CX',i,i+1) for i in range(n-1)];t=time.perf_counter();s=sparse(n,ghz,max_support=2);elapsed=time.perf_counter()-t
    assert s.probabilities()=={0:__import__('fractions').Fraction(1,2),(1<<n)-1:__import__('fractions').Fraction(1,2)}
    t=time.perf_counter();m=mps(n,ghz+[('T',0)],2);mt=time.perf_counter()-t
    expected={'norm':1.,'all_x':math.sqrt(.5),'y_first_all_x':math.sqrt(.5),'end_zz':1.,'first_z':0.}
    actual={'norm':m.norm_squared(),'all_x':m.expectation_product({i:X for i in range(n)}).real,
       'y_first_all_x':m.expectation_product({0:Y,**{i:X for i in range(1,n)}}).real,
       'end_zz':m.expectation_product({0:Z,n-1:Z}).real,'first_z':m.expectation_product({0:Z}).real}
    assert max(abs(actual[k]-v) for k,v in expected.items())<=ATOL and m.discarded_norm_sum<=ATOL
    product=[g for i in range(n) for g in [('H',i),('T',i)]];t=time.perf_counter();p=mps(n,product,1);pt=time.perf_counter()-t
    # Analytic product |+pi/4>^n; all local X,Y and Z expectations independently known.
    local=max(abs(p.expectation_product({i:g}).real-v) for i in range(n) for g,v in [(X,math.sqrt(.5)),(Y,math.sqrt(.5)),(Z,0.)])
    assert abs(p.norm_squared()-1)<=ATOL and local<=ATOL and p.discarded_norm_sum<=ATOL
    q=SparseQuantum(n,max_support=1024)
    for i in range(10):q.gate('H',i)
    before=q.amplitudes()
    try:q.gate('H',10)
    except ValueError as e:assert 'support budget' in str(e) and q.amplitudes()==before
    else:raise AssertionError('sparse overflow accepted')
    return {'64_qubit_ghz_clifford_exact_sparse':{'support':s.support,'probability_mass':str(sum(s.probabilities().values())),'time_s':elapsed},
       '64_qubit_ghz_with_T_mps':{'measured':actual,'expected':expected,'stored_complex_coefficients':m.stored_amplitudes,
         'coefficient_bytes':16*m.stored_amplitudes,'bond':m.max_actual_bond,'discarded_norm_estimate':m.discarded_norm_sum,'time_s':mt},
       '64_qubit_dense_support_product_with_T_mps':{'norm':p.norm_squared(),'max_local_observable_error':local,'stored_complex_coefficients':p.stored_amplitudes,
         'coefficient_bytes':16*p.stored_amplitudes,'bond':p.max_actual_bond,'time_s':pt},
       'sparse_expanding_support_negative_control':{'aborted_after_successful_hadamards':q.steps,'support':q.support,'state_unchanged':True},
       'hypothetical_complex128_dense_state_bytes':str(16*(1<<n))}

def entanglement_control():
    # 8 Bell pairs cross the central cut: exact Schmidt rank 256, above max bond 128.
    n=16;c=[('H',i) for i in range(n//2)]+[('CX',i,i+n//2) for i in range(n//2)]
    low=compare(n,c,bond=8)
    high=compare(n,c,bond=128)
    assert not low['mps_admitted'] and not high['mps_admitted'] # no silent approximate success
    # A smaller control has rank 16: the same method is accurate when representable.
    n2=8;small=compare(n2,[('H',i) for i in range(n2//2)]+[('CX',i,i+n2//2) for i in range(n2//2)],bond=16,with_sparse=True)
    assert small['mps_admitted']
    return {'rank256_bond8':low,'rank256_bond128':high,'rank16_bond16':small}

def run():
    panel=random_panel();assert all(x['mps_admitted'] for x in panel)
    assert all(x['sparse_l2_error']<=ATOL and x['sparse_exact_probability_mass']=='1' for x in panel if 'sparse_l2_error' in x)
    return {'scope':'Existing AXIOM-GTC sparse and MPS backends, independent dense bit-index and analytic controls; not hardware or quantum-advantage evidence',
      'backend_commit':'1a415ed21be82267e7abbf47b7541ab396ac1b1b','python':platform.python_version(),'numpy':np.__version__,
      'acceptance_l2_and_discarded_norm_tolerance':ATOL,'dense_reference_panel':panel,'large_families':large_families(),'entanglement_negative_controls':entanglement_control()}

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    args.out.write_text(json.dumps(run(),indent=2)+'\n')
