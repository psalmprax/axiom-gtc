"""Cross-check certified continuum observable charts and expose failures."""
import argparse,hashlib,importlib.util,json,math,random,time,statistics
from pathlib import Path
import numpy as np
from fractions import Fraction as F
import mpmath as mp
from axiom_gtc.continuous_heisenberg import PhaseAngle,compile_continuous,expectation,adaptive_expectation,observable_slice
from axiom_gtc.quantum_next_token import QuantumFeatures

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("independent_dense_test",ROOT/"tests/test_continuous_heisenberg_r21.py")
test=importlib.util.module_from_spec(spec);spec.loader.exec_module(test)
dense_reference=test.dense_reference;dense_expect=test.dense_expect

def certify(r,reference,tol=2e-11):
    if not r["lower"]-tol<=reference<=r["upper"]+tol:
        raise AssertionError((r,reference))
    return {**r,"reference":reference,"absolute_error":abs(r["estimate"]-reference)}

def compare(n,ops,obs,reference,basis=0,cap=1024,tol=1e-8,ablations=True):
    t=time.perf_counter();p=compile_continuous(n,ops);compile_time=time.perf_counter()-t
    modes={"full_chart":{}}
    if ablations:
        modes.update({"naive":{"reachability":False,"quotient":False,"factorize":False,"lightcone":False},
                      "reachability":{"quotient":False,"factorize":False,"lightcone":False},
                      "quotient":{"factorize":False,"lightcone":False},
                      "cone_only":{"reachability":False,"quotient":False,"factorize":False}})
    out={}
    for name,kw in modes.items():
        t=time.perf_counter()
        vals=[certify(expectation(p,x,z,basis=basis,max_terms=cap,tolerance=tol,**kw),ref)
              for (x,z),ref in zip(obs,reference)]
        out[name]={"values":vals,"seconds":time.perf_counter()-t,
                   "admitted":sum(r["admitted"] for r in vals),
                   "peak_retained":max(r["peak_retained"] for r in vals),
                   "peak_expanded":max(r["peak_expanded"] for r in vals),
                   "total_contributions":sum(r["contributions"] for r in vals),
                   "max_diameter":max(r["diameter"] for r in vals),
                   "max_reference_error":max(r["absolute_error"] for r in vals)}
    return {"n":n,"observables":[list(q) for q in obs],"cap_per_factor":cap,"tolerance":tol,
            "compile_seconds":compile_time,"rotations":len(p.rotations),"routes":out}

def mp_angle(a):
    if not isinstance(a,PhaseAngle):a=PhaseAngle.radians(a)
    return mp.mpf(a.r.numerator)/a.r.denominator+mp.pi*a.p.numerator/a.p.denominator

def mp_reference(n,ops,basis):
    # Independent high-precision amplitude replay. Uses explicit index action.
    v=[mp.mpc(0) for _ in range(1<<n)];v[basis]=1
    for op,*w in ops:
        if op=="R":
            x,z,a=w;a=mp_angle(a);c,s=mp.cos(a/2),mp.sin(a/2)
            out=[c*t for t in v]
            for i,t in enumerate(v):
                ph=(1j)**((x&z).bit_count()%4)*(-1 if (i&z).bit_count()&1 else 1)
                out[i^x]+=-mp.j*s*mp.mpc(ph)*t
            v=out
        elif op=="H":
            bit=1<<w[0];out=[mp.mpc(0) for _ in v]
            for i,t in enumerate(v):
                out[i&~bit]+=t/mp.sqrt(2);out[i|bit]+=t*(-1 if i&bit else 1)/mp.sqrt(2)
            v=out
        elif op=="CX":
            a,b=w;out=[mp.mpc(0) for _ in v]
            for i,t in enumerate(v):out[i^((1<<b) if i>>a&1 else 0)]=t
            v=out
        elif op=="S":
            v=[t*(mp.j if i>>w[0]&1 else 1) for i,t in enumerate(v)]
        else:raise ValueError(op)
    return v

def high_precision():
    mp.mp.dps=75
    rng=random.Random(92121);errors=[];widths=[];count=0
    for j in range(12):
        n=4;ops=[]
        for _ in range(18):
            op=rng.choice(("H","CX","S","R","R","R"))
            if op=="R":
                a=PhaseAngle.pi(rng.randrange(-17,18),19) if rng.random()<.5 else rng.uniform(-5.,5.)
                ops.append((op,rng.randrange(16),rng.randrange(16),a))
            elif op=="CX":ops.append((op,*rng.sample(range(n),2)))
            else:ops.append((op,rng.randrange(n)))
        b=rng.randrange(16);v=mp_reference(n,ops,b);p=compile_continuous(n,ops)
        for _ in range(5):
            x,z=rng.randrange(16),rng.randrange(16)
            ref=mp.re(mp.fsum(mp.conj(v[i^x])*v[i]*mp.mpc((1j)**((x&z).bit_count()%4))*
                             (-1 if (i&z).bit_count()&1 else 1) for i in range(len(v))))
            r=expectation(p,x,z,basis=b)
            assert mp.mpf(r["lower"])-mp.mpf("1e-65")<=ref<=mp.mpf(r["upper"])+mp.mpf("1e-65"),(r,str(ref))
            assert r["admitted"];count+=1;errors.append(float(abs(mp.mpf(r["estimate"])-ref)));widths.append(r["diameter"])
    return {"checks":count,"decimal_digits":mp.mp.dps,"all_enclosed":True,"max_error":max(errors),"max_diameter":max(widths)}

def sparse_forward(rot,basis=0):
    # Independent forward amplitudes in physical computational labels.
    v={basis:1+0j}
    for _,x,z,a in rot:
        t=a.as_float() if isinstance(a,PhaseAngle) else a;c,s=math.cos(t/2),math.sin(t/2)
        out={}
        for i,vv in v.items():
            out[i]=out.get(i,0j)+c*vv
            j=i^x;ph=(1j)**((x&z).bit_count()%4)*(-1 if (i&z).bit_count()&1 else 1)
            out[j]=out.get(j,0j)-1j*s*ph*vv
        v={k:w for k,w in out.items() if w}
    return v

def sparse_expect(v,x,z):
    return sum(v.get(i^x,0j).conjugate()*val*(1j)**((x&z).bit_count()%4)*
               (-1 if (i&z).bit_count()&1 else 1) for i,val in v.items()).real

def low_rank_64():
    rng=random.Random(92164);n=64
    axes=[(1<<j)|(rng.getrandbits(n-4)<<4) for j in range(4)]
    def xword(k):return reduce_xor(axes,k)
    ops=[("R",xword(rng.randrange(16)),rng.getrandbits(n),rng.uniform(-1.3,1.3)) for _ in range(72)]
    t=time.perf_counter();v=sparse_forward(ops);ref_seconds=time.perf_counter()-t
    assert len(v)==16 and abs(sum(abs(a)**2 for a in v.values())-1)<1e-12
    obs=[(xword(k),rng.getrandbits(n)) for k in (0,1,3,7,15)]
    refs=[sparse_expect(v,x,z) for x,z in obs]
    row=compare(n,ops,obs,refs,cap=512,tol=1e-8)
    row["independent_sparse_reference"]={"support":len(v),"seconds":ref_seconds,
            "note":"rank-four connected translation subspace; sparse state route is a strong comparator"}
    return row

def reduce_xor(axes,k):
    x=0
    for j,a in enumerate(axes):
        if k>>j&1:x^=a
    return x

def bell64():
    rng=random.Random(92165);ops=[];local=[]
    for i in range(32):
        a,b=i,i+32
        g=[("H",0),("CX",0,1),("RX",0,rng.uniform(.02,.15)),("RZ",1,rng.uniform(.02,.15)),
           ("R",3,0,rng.uniform(.02,.15)),("RY",1,rng.uniform(.02,.15))]
        local.append(g)
        for op,*w in g:
            if op=="R":ops.append((op,sum(1<<q for j,q in enumerate((a,b)) if w[0]>>j&1),
                                        sum(1<<q for j,q in enumerate((a,b)) if w[1]>>j&1),w[2]))
            elif op in ("H",):ops.append((op,(a,b)[w[0]]))
            elif op=="CX":ops.append((op,a,b))
            else:ops.append((op,(a,b)[w[0]],w[1]))
    t=time.perf_counter()
    states=[dense_reference(2,g) for g in local]
    refs=[math.prod(dense_expect(v,0,3) for v in states),math.prod(dense_expect(v,3,0) for v in states)]
    ref_seconds=time.perf_counter()-t
    full=(1<<64)-1
    row=compare(64,ops,[(0,full),(full,0)],refs,cap=128,tol=1e-8)
    row["independent_factor_reference"]={"pair_count":32,"initial_bell_schmidt_rank":str(1<<32),
        "seconds":ref_seconds,"note":"independent two-qubit forward simulation and product, not generic 64-qubit state"}
    return row

def circuit_slice_panel(n,ops,obs,refs):
    from qiskit import QuantumCircuit,transpile
    from qiskit.quantum_info import Pauli
    from qiskit_aer import AerSimulator
    p=compile_continuous(n,ops)
    def basis(qc,x,z,inverse=False):
        for i in range(n):
            a,b=(x>>i)&1,(z>>i)&1
            if a and not b:qc.h(i)
            elif a and b:
                if inverse:qc.h(i);qc.s(i)
                else:qc.sdg(i);qc.h(i)
    def emit(qc,x,z,ang):
        wires=[j for j in range(n) if (x|z)>>j&1]
        if not wires:return
        t=wires[-1];basis(qc,x,z)
        for q in wires[:-1]:qc.cx(q,t)
        qc.rz(ang,t)
        for q in reversed(wires[:-1]):qc.cx(q,t)
        basis(qc,x,z,inverse=True)
    def original():
        qc=QuantumCircuit(n)
        for op,*w in ops:
            if op=="R":emit(qc,w[0],w[1],w[2].as_float() if isinstance(w[2],PhaseAngle) else w[2])
            elif op in ("RX","RY","RZ"):getattr(qc,op.lower())(w[1],w[0])
            else:getattr(qc,op.lower())(*w)
        return qc
    sim=AerSimulator(method="matrix_product_state",matrix_product_state_truncation_threshold=0,max_parallel_threads=1)
    results=[]
    for (x,z),ref in zip(obs,refs):
        sl=observable_slice(p,x,z)
        qc0=original();qc1=QuantumCircuit(n)
        for (a,b),t in sl["rotations"]:emit(qc1,a,b,t.as_float())
        arms={}
        for name,qc,readout,sign in (("original",qc0,(x,z),1),("sliced",qc1,sl["readout"],sl["sign"])):
            basis(qc,*readout)
            t=time.perf_counter();q=transpile(qc,basis_gates=["rz","sx","x","cx"],optimization_level=3,seed_transpiler=921)
            compile_seconds=time.perf_counter()-t
            counts=dict(q.count_ops());depth=q.depth()
            label="".join("Z" if (readout[0]|readout[1])>>j&1 else "I" for j in reversed(range(n)))
            q.save_expectation_value(Pauli(label),list(range(n)),label="out")
            t=time.perf_counter();res=sim.run(q).result();elapsed=time.perf_counter()-t
            assert res.success
            measured=sign*float(res.data(0)["out"])
            assert abs(measured-ref)<1e-8,(name,ref,measured)
            arms[name]={"counts":counts,"cx":counts.get("cx",0),"gate_total":sum(counts.values()),
                        "depth":depth,"expectation":measured,"absolute_error":abs(measured-ref),
                        "compile_seconds":compile_seconds,"mps_seconds":elapsed}
        results.append({"observable":[x,z],"active_rotation_count":len(sl["rotations"]),
                        "sign":sl["sign"],"readout":sl["readout"],"arms":arms})
    return {"scope":"observable-specific circuit equality, same all-to-all rz/sx/x/cx basis and Qiskit O3; not whole-output equivalence",
            "results":results}


def chain64():
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    rng=random.Random(92166);n=64;ops=[];qc=QuantumCircuit(n)
    for i in range(n):
        a=rng.uniform(-1.2,1.2);ops.append(("RY",i,a));qc.ry(a,i)
    for layer in range(3):
        for i in range(layer%2,n-1,2):
            ops.append(("CX",i,i+1));qc.cx(i,i+1)
            a=rng.uniform(-.7,.7);ops.append(("R",0,(3<<i),a));qc.rzz(a,i,i+1)
        for i in range(n):
            op="RX" if layer%2==0 else "RZ";a=rng.uniform(-.8,.8)
            ops.append((op,i,a));getattr(qc,op.lower())(a,i)
    qc.save_matrix_product_state(label="mps")
    t=time.perf_counter();result=AerSimulator(method="matrix_product_state",matrix_product_state_truncation_threshold=0,
                                             max_parallel_threads=1).run(qc).result()
    assert result.success
    tensors,weights=result.data(0)["mps"]
    sim_time=time.perf_counter()-t
    I=np.eye(2);X=np.array([[0,1],[1,0]]);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1])
    def measure(x,z):
        env=np.array([[1+0j]])
        for i,pair in enumerate(tensors):
            mat=(I,X,Z,Y)[((x>>i)&1)+2*((z>>i)&1)]
            env=sum(mat[a,b]*np.asarray(pair[a]).conj().T@env@np.asarray(pair[b]) for a in range(2) for b in range(2))
            if i<len(weights):
                w=np.asarray(weights[i]);env=w[:,None]*env*w[None,:]
        return env.item()
    assert abs(measure(0,0)-1)<1e-8
    obs=[(0,1<<31),(1<<31,0),(3<<30,0),(0,3<<31),(1<<31,1<<31)]
    refs=[measure(x,z).real for x,z in obs]
    row=compare(n,ops,obs,refs,cap=512,tol=1e-7)
    row["independent_aer_mps"]={"seconds":sim_time,"max_bond":max(map(len,weights)),"norm_squared":float(measure(0,0).real)}
    p=compile_continuous(n,ops)
    refine=adaptive_expectation(p,*obs[3],initial_terms=512,max_terms=8192,tolerance=1e-7,max_work=5_000_000)
    assert refine["lower"]-2e-11<=refs[3]<=refine["upper"]+2e-11
    row["adaptive_hard_observable"]={**refine,"reference":refs[3]}
    row["actual_circuit_slices"]=circuit_slice_panel(n,ops,obs,refs)
    return row

def truncation():
    rng=random.Random(92170);n=10
    axes=[(rng.randrange(1<<n),rng.randrange(1<<n),rng.uniform(-1.,1.)) for _ in range(48)]
    obs=(0,1)
    rows=[]
    for scale in (.001,.015,.1,.6):
        ops=[("R",x,z,a*scale) for x,z,a in axes]
        v=dense_reference(n,ops);ref=dense_expect(v,*obs)
        p=compile_continuous(n,ops)
        attempts={}
        for cap in (8,32,128):
            for clique in (False,True):
                ret=certify(expectation(p,*obs,max_terms=cap,tolerance=.01,cliques=clique,factorize=False),ref)
                attempts[f"{cap}_{'clique' if clique else 'l1'}"]=ret
        rows.append({"angle_scale":scale,"reference":ref,"attempts":attempts})
    return rows

def hybrid_readout():
    rng=np.random.default_rng(92173)
    model=QuantumFeatures();obs=[(0,1<<q) for q in range(8)]+[(0,3<<q) for q in range(7)]+[(1<<q,0) for q in range(8)]
    rows=[]
    for name in ("qtransformer-checkpoints-ry.npz","qtransformer-sparse-second-ry.npz"):
        path=ROOT/"docs/evidence/axiom-ir-r6-continuum-full"/name
        theta=np.asarray(np.load(path,allow_pickle=False)["block2.ffn.circuit.theta"],dtype=np.float64)
        x=rng.uniform(-1.,1.,size=(8,8))
        t=time.perf_counter();reference=model.features(x,theta);ref_seconds=time.perf_counter()-t
        attempt=[];gradients=[];t=time.perf_counter()
        for row,xv in enumerate(x):
            ops=[("RY",q,float(np.pi*xv[q]/2)) for q in range(8)]
            indices=[]
            for layer in range(2):
                for q in range(8):
                    indices.append(len(ops));ops.append(("RY",q,float(theta[layer*8+q])))
                for q in list(range(layer%2,7,2))+list(range(1-layer%2,7,2)):
                    ops.append(("CX",q,q+1))
            p=compile_continuous(8,ops)
            for i,(a,b) in enumerate(obs):
                res=certify(expectation(p,a,b),float(reference[row,i]))
                assert res["admitted"];attempt.append(res)
            if row==0:
                # Single gate parameter-shift, same exact continuous generator.
                idx=indices[3];original=ops[idx]
                changed=[]
                for si in (1,-1):
                    copy=list(ops);copy[idx]=("RY",original[1],PhaseAngle.radians(original[2])+PhaseAngle.pi(si,2))
                    changed.append(compile_continuous(8,copy))
                plus=theta.copy();minus=theta.copy();plus[3]+=np.pi/2;minus[3]-=np.pi/2
                ref=(model.features(xv[None,:],plus)-model.features(xv[None,:],minus))[0]/2
                for i,(a,b) in enumerate(obs):
                    one,two=(expectation(c,a,b) for c in changed)
                    lo=math.nextafter((one["lower"]-two["upper"])/2,-math.inf)
                    hi=math.nextafter((one["upper"]-two["lower"])/2,math.inf)
                    assert lo-2e-12<=ref[i]<=hi+2e-12
                    gradients.append({"lower":lo,"upper":hi,"reference":float(ref[i])})
        rows.append({"checkpoint":name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                     "hidden_inputs":"8 fixed-seed synthetic hidden rows; trained theta unchanged",
                     "features_checked":len(attempt),"gradient_components_checked":len(gradients),
                     "maximum_reference_error":max(r["absolute_error"] for r in attempt),
                     "max_interval_diameter":max(r["diameter"] for r in attempt),
                     "dense_readout_seconds":ref_seconds,"certification_plus_gradient_seconds":time.perf_counter()-t,
                     "exact_feature_receipts":attempt,"gradient_receipts":gradients})
    return rows

def coherent_interference():
    from scipy.linalg import expm
    from scipy.special import gammaln
    from scipy.stats import poisson
    from axiom_gtc.coherent_phase_geometry import CoherentInterferometer
    mp.mp.dps=75
    cases={
        "closed_loop":[("D",1,1,0),("D",1,0,F(1,2)),("D",1,-1,0),("D",1,0,F(-1,2))],
        "open_mixed_path":[("D",2,F(2,3),F(1,3)),("D",1,F(1,2),F(-2,3)),
                           ("Q",2,1),("D",0,F(-1,4),F(1,2)),("D",1,F(1,5),F(1,7)),("Q",1,3)],
        "large_infinite_support":[("D",2,40,0),("D",1,0,F(1,10))],
    }
    out={}
    for name,ops in cases.items():
        t=time.perf_counter();state=CoherentInterferometer().apply(ops);f=state.fringe()
        timing=time.perf_counter()-t
        c=state.fock_cutoff(1e-8)
        assert c["admitted"]
        a,b=state.zero,state.one
        r=lambda v:mp.mpf(v.numerator)/v.denominator
        alpha=mp.mpc(r(a.real),r(a.imag));beta=mp.mpc(r(b.real),r(b.imag))
        ref=mp.exp(-(abs(alpha)**2+abs(beta)**2)/2+mp.conj(alpha)*beta+mp.j*(r(b.phase)-r(a.phase)))
        for v,k in ((mp.re(ref),"X"),(mp.im(ref),"Y")):
            assert mp.mpf(f[k][0])-mp.mpf("1e-65")<=v<=mp.mpf(f[k][1])+mp.mpf("1e-65")
        true_tail=sum(poisson.sf(c["cutoff"]-1,float(x)) for x in f["mean_photons"])/2
        assert true_tail<=c["tail_probability_upper"]+1e-25
        row={"fringe":{"X":f["X"],"Y":f["Y"]},
             "relative_phase_radians":str(f["phase_radians"]),
             "squared_separation":str(f["squared_phase_space_separation"]),
             "mean_photons":[float(x) for x in f["mean_photons"]],
             "high_precision_reference":[float(mp.re(ref)),float(mp.im(ref))],
             "certified_final_projection":c,"independent_scipy_tail":float(true_tail),
             "analytic_branch_seconds":timing}
        # Independent final Fock projection, avoiding underflow using log(n!).
        k=c["cutoff"];indices=np.arange(k,dtype=float);vectors=[]
        for branch in (a,b):
            z=complex(float(branch.real),float(branch.imag))
            if not z:
                v=np.zeros(k,complex);v[0]=1
            else:
                v=np.exp(-abs(z)**2/2+indices*np.log(abs(z))-.5*gammaln(indices+1)+1j*indices*np.angle(z))
            vectors.append(v*np.exp(1j*float(branch.phase)))
        norm=(np.vdot(vectors[0],vectors[0]).real+np.vdot(vectors[1],vectors[1]).real)/2
        fock_fringe=np.vdot(vectors[0],vectors[1])/norm
        error=abs(fock_fringe-complex(ref))
        assert error<=c["observable_error_upper"]+2e-10
        row["independent_final_fock_projection"]={"normalized_fringe":[fock_fringe.real,fock_fringe.imag],
             "complex_difference":float(error),"norm_squared_before_normalization":float(norm)}
        if name!="large_infinite_support":
            finite=[]
            for cutoff in (24,48):
                aa=np.diag(np.sqrt(np.arange(1,cutoff)),1).astype(complex);adj=aa.conj().T
                states=[np.eye(1,cutoff,dtype=complex)[0] for _ in range(2)]
                for op,which,*w in ops:
                    for j in (range(2) if which==2 else (which,)):
                        if op=="D":
                            delta=complex(float(w[0]),float(w[1]))
                            states[j]=expm(delta*adj-delta.conjugate()*aa)@states[j]
                        else:
                            states[j]=np.exp(-1j*np.pi/2*w[0]*np.arange(cutoff))*states[j]
                vv=np.vdot(states[0],states[1]);e=abs(vv-complex(ref))
                finite.append({"cutoff":cutoff,"fringe":[vv.real,vv.imag],"difference":float(e)})
            assert finite[-1]["difference"]<1e-10
            row["independent_truncated_operator_replay"]=finite
        out[name]=row
        print("coherent",name,"cutoff",c["cutoff"],"observable bound",c["observable_error_upper"],flush=True)
    return out

def dense_scaling():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Pauli
    from qiskit_aer import AerSimulator
    rows=[]
    for n in (18,24):
        rng=random.Random(92180+n);qc=QuantumCircuit(n);ops=[]
        for q in range(n):
            a=rng.uniform(-1.5,1.5);ops.append(("RY",q,a));qc.ry(a,q)
        for layer in range(3):
            for q in range(layer%2,n-1,2):
                ops.append(("CX",q,q+1));qc.cx(q,q+1)
            for q in range(n):
                op="RZ" if layer%2 else "RX";a=rng.uniform(-1.,1.)
                ops.append((op,q,a));getattr(qc,op.lower())(a,q)
        obs=[(0,1<<(n//2)),(1<<(n//2),0),(0,3<<(n//2))]
        for i,(x,z) in enumerate(obs):
            label="".join("IXZY"[((x>>q)&1)+2*((z>>q)&1)] for q in reversed(range(n)))
            qc.save_expectation_value(Pauli(label),list(range(n)),label=f"o{i}")
        external={}
        for method in ("matrix_product_state","statevector"):
            sim=AerSimulator(method=method,max_parallel_threads=1,matrix_product_state_truncation_threshold=0)
            ts=[]
            for _ in range(2):
                t=time.perf_counter();res=sim.run(qc).result();ts.append(time.perf_counter()-t)
                assert res.success
                refs=[float(res.data(0)[f"o{i}"]) for i in range(len(obs))]
            external[method]={"seconds_median":statistics.median(ts),"values":refs}
        assert np.allclose(external["statevector"]["values"],external["matrix_product_state"]["values"],rtol=0,atol=1e-10)
        ts=[]
        for _ in range(2):
            t=time.perf_counter();p=compile_continuous(n,ops)
            vals=[certify(expectation(p,x,z),ref) for (x,z),ref in zip(obs,external["statevector"]["values"])]
            ts.append(time.perf_counter()-t)
        assert all(v["admitted"] for v in vals)
        rows.append({"n":n,"dense_complex_amplitudes":1<<n,"external":external,
                     "chart_seconds_median":statistics.median(ts),"values":vals})
        print("dense scale",n,"times",[external[k]["seconds_median"] for k in ("statevector","matrix_product_state")],statistics.median(ts),flush=True)
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    data={"scope":"continuous Pauli observable enclosures; exact structural identities and rigorous numerical/truncation bounds, not arbitrary 64-qubit state or physical QEC"}
    for name,fn in (("high_precision",high_precision),("low_rank_64",low_rank_64),
                    ("bell64",bell64),("chain64",chain64),("truncation",truncation),("hybrid_readout",hybrid_readout),
                    ("coherent_infinite_support",coherent_interference),("dense_scaling",dense_scaling)):
        t=time.perf_counter();data[name]=fn();data[name+"_elapsed_seconds"]=time.perf_counter()-t
        if isinstance(data[name],dict) and "routes" in data[name]:
            print(name,{k:(v["admitted"],v["peak_retained"],v["total_contributions"],v["max_diameter"]) for k,v in data[name]["routes"].items()},flush=True)
        else:print(name,"done",round(data[name+"_elapsed_seconds"],3),flush=True)
        args.out.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
if __name__=="__main__":main()
