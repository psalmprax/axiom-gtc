"""Broad adversarial test of R21, plus commuting joint readout and route selection."""
import argparse,collections,json,math,random,time
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit.quantum_info import Pauli as QPauli,Statevector
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel,depolarizing_error
import qiskit,qiskit_aer
from axiom_gtc.continuous_heisenberg import PhaseAngle,compile_continuous,observable_slice,expectation
from axiom_gtc.joint_observable_compiler import (
    joint_observable_slice,primitive_operator_cone,commuting_readout,group_observables,plan_score,select_resource_plan,
)
from axiom_gtc.exact_frame_simulator import Pauli
from axiom_gtc.mixed_radix_circuit import MixedRadixCompiler,Operation,packed_circuit

BASIS=["rz","sx","x","cx"]
PRIMITIVE_BASIS=["h","s","sdg","t","tdg","x","y","z","cx","cz","swap","rx","ry","rz","rxx","ryy","rzz","cp"]
SEED=20261229

def qlabel(n,x,z):
    return "".join("IXZY"[((x>>q)&1)+2*((z>>q)&1)] for q in reversed(range(n)))

def product_paulis(obs):
    p=Pauli(0,0)
    for x,z in obs:p=p@Pauli(x,z,(x&z).bit_count())
    d=(p.p-(p.x&p.z).bit_count())&3
    if d&1:raise ArithmeticError("noncommuting product")
    return p.x,p.z,-1 if d==2 else 1

def primitive(qc):
    decomposed=transpile(qc,basis_gates=PRIMITIVE_BASIS,optimization_level=0,seed_transpiler=SEED)
    out=[]
    if decomposed.layout is not None:
        # Level zero should keep native SWAP (in the declared basis).
        # Reject a nontrivial primitive layout rather than mislabeling axes.
        if list(decomposed.layout.initial_index_layout(filter_ancillas=True))!=list(range(qc.num_qubits)) or list(decomposed.layout.final_index_layout(filter_ancillas=True))!=list(range(qc.num_qubits)):
            raise ValueError("unexpected primitive translation permutation")
    for inst in decomposed.data:
        op=inst.operation.name.upper();w=tuple(decomposed.find_bit(q).index for q in inst.qubits)
        if op in ("H","S","SDG","X","Y","Z","CX","CZ","SWAP"):
            out.append((op,*w));continue
        if op in ("T","TDG"):
            out.append(("R",0,1<<w[0],PhaseAngle.pi(1 if op=="T" else -1,4)));continue
        if op in ("RX","RY","RZ","RXX","RYY","RZZ"):
            mask=sum(1<<j for j in w)
            out.append(("R",mask if "X" in op or "Y" in op else 0,
                        mask if "Z" in op or "Y" in op else 0,float(inst.operation.params[0])))
            continue
        if op=="CP":
            a,b=w;t=float(inst.operation.params[0])
            out.extend((("R",0,1<<a,t/2),("R",0,1<<b,t/2),("R",0,(1<<a)|(1<<b),-t/2)))
            continue
        raise ValueError(f"unsupported translated gate {op}")
    return tuple(out)

def emit_rotation(qc,x,z,a):
    w=[j for j in range(qc.num_qubits) if (x|z)>>j&1]
    if not w:return
    t=w[-1]
    for j in w:
        if x>>j&1:
            if z>>j&1:qc.sdg(j)
            qc.h(j)
    for j in w[:-1]:qc.cx(j,t)
    qc.rz(a.as_float() if isinstance(a,PhaseAngle) else a,t)
    for j in reversed(w[:-1]):qc.cx(j,t)
    for j in reversed(w):
        if x>>j&1:
            qc.h(j)
            if z>>j&1:qc.s(j)

def gate_program(n,rows):
    q=QuantumCircuit(n)
    for op,*w in rows:
        if op=="R":emit_rotation(q,*w)
        else:getattr(q,op.lower())(*w)
    return q

def wire_cone(qc,obs):
    mask=0
    for x,z in obs:mask|=x|z
    keep=[]
    for inst in reversed(qc.data):
        w=[qc.find_bit(q).index for q in inst.qubits];g=sum(1<<q for q in w)
        if mask&g:
            keep.append((inst.operation,w));mask|=g
    out=QuantumCircuit(qc.num_qubits)
    for op,w in reversed(keep):out.append(op,w)
    return out

def counts(q):
    c=dict(q.count_ops())
    return {"cx":int(c.get("cx",0)),"total_gates":int(sum(c.values())),
            "max_depth":int(q.depth()),"settings":1,"counts":c}

def plan_metrics(items):
    return {"cx":sum(d["cx"] for d in items),"total_gates":sum(d["total_gates"] for d in items),
            "max_depth":max(d["max_depth"] for d in items),"settings":len(items),
            "depth_sum":sum(d["max_depth"] for d in items),
            "verified_products":sum(d["verified_products"] for d in items),
            "max_error":max(d["max_error"] for d in items)}

def random_prep(q,r):
    for i in range(q.num_qubits):
        q.ry(r.uniform(-1,1),i);q.rz(r.uniform(-.7,.7),i)

def family(name,n,seed):
    r=random.Random(seed);q=QuantumCircuit(n)
    if name=="GHZ":
        q.h(0)
        for i in range(1,n):q.cx(0,i)
        q.rz(r.uniform(-1,1),0)
    elif name=="QFT":
        random_prep(q,r)
        for i in range(n):
            q.h(i)
            for j in range(i+1,n):q.cp(math.pi/2**(j-i),j,i)
        for i in range(n//2):q.swap(i,n-1-i)
    elif name=="QAOA":
        for i in range(n):q.h(i)
        for layer in range(2):
            for i in range(n):q.rzz(r.uniform(-1,1),i,(i+1)%n)
            for i in range(n):q.rx(r.uniform(-1,1),i)
    elif name=="hardware_ansatz":
        random_prep(q,r)
        for layer in range(4):
            for i in range(n):q.ry(r.uniform(-1.5,1.5),i);q.rz(r.uniform(-1.5,1.5),i)
            for i in range(layer%2,n-1,2):q.cx(i,i+1)
            q.cx(n-1,0)
    elif name=="random_clifford_t":
        for _ in range(8*n):
            i=r.randrange(n);op=r.choice(("h","s","t","tdg","x","cx","cx","cz"))
            if op in ("cx","cz"):
                j=(i+1+r.randrange(n-1))%n
                getattr(q,op)(i,j)
            else:getattr(q,op)(i)
    elif name=="Grover":
        # Four data bits, optional zero ancilla(s), genuine marked-state oracle.
        d=min(4,n);bits=list(range(d))
        for i in bits:q.h(i)
        target=r.randrange(1<<d)
        for _ in range(2):
            for i in bits:
                if not target>>i&1:q.x(i)
            q.h(d-1);q.mcx(bits[:-1],d-1);q.h(d-1)
            for i in bits:
                if not target>>i&1:q.x(i)
            for i in bits:q.h(i);q.x(i)
            q.h(d-1);q.mcx(bits[:-1],d-1);q.h(d-1)
            for i in bits:q.x(i);q.h(i)
    elif name=="coherent_repetition":
        # Coherent single-error correction, no measurement/reset or FT claim.
        for offset in range(0,n-4,5):
            q.ry(r.uniform(.1,2.),offset)
            q.cx(offset,offset+1);q.cx(offset,offset+2)
            q.x(offset+r.randrange(3))
            q.cx(offset,offset+3);q.cx(offset+1,offset+3)
            q.cx(offset+1,offset+4);q.cx(offset+2,offset+4)
            q.ccx(offset+3,offset+4,offset+1)
            q.x(offset+4);q.ccx(offset+3,offset+4,offset);q.x(offset+4)
            q.x(offset+3);q.ccx(offset+3,offset+4,offset+2);q.x(offset+3)
    elif name=="mixed_radix_arithmetic":
        c=MixedRadixCompiler(3,3,2)
        ops=[Operation("add",r.randrange(3),r.randrange(2)),Operation("residue",r.randrange(3)),
             Operation("add",2,1),Operation("low_phase",0,1)]
        width,gs=packed_circuit(c.compile(ops,"adaptive"),c.base)
        q=QuantumCircuit(width);n=width
        for i in range(c.base):q.h(i)
        for g in gs:
            if g.kind=="CCZ":
                q.h(g.wires[-1]);q.ccx(*g.wires);q.h(g.wires[-1])
            else:getattr(q,g.kind.lower())(*g.wires)
    elif name=="spin_dynamics":
        random_prep(q,r)
        for layer in range(3):
            for i in range(n):q.rx(r.uniform(-.8,.8),i)
            for i in range(n-1):q.rzz(r.uniform(-.8,.8),i,i+1)
            for i in range(layer%2,n-1,2):q.rxx(r.uniform(-.5,.5),i,i+1)
    elif name=="dense_noncommuting":
        random_prep(q,r)
        for j in range(4*n):
            w=r.sample(range(n),r.randint(2,min(5,n)));x=z=0
            for i in w:
                label=r.choice("XYZ")
                if label in "XY":x|=1<<i
                if label in "YZ":z|=1<<i
            emit_rotation(q,x,z,r.uniform(-1.4,1.4))
    else:raise ValueError(name)
    return q

def targets(n,seed):
    r=random.Random(seed)
    q=n//2;j=(q+1)%n
    # Deliberately include compatible/non-QWC commuting, noncommuting and
    # global Pauli observables. The pair XX,YY,ZZ commutes.
    return ((0,1<<q),(0,(1<<q)|(1<<j)),((1<<q)|(1<<j),0),
            ((1<<q)|(1<<j),(1<<q)|(1<<j)),(1<<q,0),(0,(1<<n)-1))

def product_targets(obs):
    out=[]
    for mask in range(1,1<<len(obs)):
        bits=[i for i in range(len(obs)) if mask>>i&1]
        x,z,s=product_paulis([obs[i] for i in bits])
        out.append((bits,x,z,s))
    return out

class Case:
    def __init__(self,qc,obs,seed,line=False):
        self.qc=qc;self.n=qc.num_qubits;self.obs=obs;self.seed=seed;self.line=line
        self.primitive=primitive(qc);self.compiled=compile_continuous(self.n,self.primitive)
        self.cache={};self.ref_cache={};self.artifacts={}
        self.sim=AerSimulator(method="matrix_product_state",matrix_product_state_truncation_threshold=0,max_parallel_threads=1)
        if self.n<=14:
            self.reference=Statevector.from_instruction(qc)
            # A second arbitrary coherent input for modest width; unlike
            # zero-state-only validation this challenges operator equivalence.
            if self.n<=9:
                rng=np.random.default_rng(seed);v=rng.normal(size=1<<self.n)+1j*rng.normal(size=1<<self.n)
                v/=np.linalg.norm(v);self.init=Statevector(v);self.reference_random=self.init.evolve(qc)
            else:self.init=None;self.reference_random=None
        else:self.reference=None;self.init=None;self.reference_random=None
    def references(self,group):
        obs=[self.obs[i] for i in group];targets=product_targets(obs)
        key=tuple(group)
        if key in self.ref_cache:return self.ref_cache[key]
        refs=[];random_refs=[]
        if self.reference is not None:
            for _,x,z,s in targets:
                p=QPauli(qlabel(self.n,x,z));refs.append(s*float(self.reference.expectation_value(p).real))
                if self.reference_random is not None:
                    random_refs.append(s*float(self.reference_random.expectation_value(p).real))
        else:
            q=self.qc.copy()
            for j,(_,x,z,s) in enumerate(targets):
                q.save_expectation_value(QPauli(qlabel(self.n,x,z)),list(range(self.n)),label=f"p{j}")
            result=self.sim.run(q).result();assert result.success
            refs=[s*float(result.data(0)[f"p{j}"]) for j,(_,x,z,s) in enumerate(targets)]
        ans=(targets,refs,random_refs);self.ref_cache[key]=ans;return ans
    def run(self,group,route):
        key=(tuple(group),route)
        if key in self.cache:return self.cache[key]
        n=self.n;obs=tuple(self.obs[i] for i in group)
        readouts=tuple((p,1) for p in obs)
        if route=="full":
            q=self.qc.copy()
        elif route=="wire_cone":
            q=wire_cone(self.qc,obs)
        elif route=="operator_cone":
            plan=primitive_operator_cone(n,self.primitive,obs)
            q=gate_program(n,plan["program"])
        elif route in ("r21_slice","r22_joint"):
            s=observable_slice(self.compiled,*obs[0]) if route=="r21_slice" else joint_observable_slice(self.compiled,obs)
            if route=="r21_slice":
                assert len(obs)==1
                readouts=((s["readout"],s["sign"]),)
            else:readouts=s["readouts"]
            q=gate_program(n,[("R",a,b,t) for (a,b),t in s["rotations"]])
        else:raise ValueError(route)
        chart=commuting_readout(n,readouts)
        for op,*w in chart.gates:getattr(q,op.lower())(*w)
        t=time.perf_counter()
        args={"basis_gates":BASIS,"optimization_level":3,"seed_transpiler":self.seed}
        if self.line:
            args.update(coupling_map=CouplingMap([[i,i+1] for i in range(n-1)]+[[i+1,i] for i in range(n-1)]),
                        layout_method="trivial",initial_layout=list(range(n)))
        compiled=transpile(q,**args)
        compile_seconds=time.perf_counter()-t
        m=counts(compiled)
        # Qiskit may elide SWAPs even without a coupling map. Account
        # for every reported initial/final permutation, not just routing.
        layout=list(compiled.layout.final_index_layout(filter_ancillas=True)) if compiled.layout is not None else list(range(n))
        initial=list(compiled.layout.initial_index_layout(filter_ancillas=True)) if compiled.layout is not None else list(range(n))
        assert sorted(layout)==list(range(n)) and sorted(initial)==list(range(n))
        if self.line:
            assert all(abs(compiled.find_bit(inst.qubits[0]).index-compiled.find_bit(inst.qubits[1]).index)==1
                       for inst in compiled.data if inst.operation.name=="cx")
        targets,refs,rrefs=self.references(group)
        expected=[]
        for bits,x,z,s in targets:
            mask=0;sign=1
            for i in bits:
                mask^=chart.z_masks[i];sign*=chart.signs[i]
            mapped=sum(1<<layout[i] for i in range(n) if mask>>i&1)
            expected.append((mapped,sign))
        self.artifacts[key]=(compiled,expected,refs)
        err=[];t=time.perf_counter()
        if n<=14:
            v=Statevector.from_instruction(compiled)
            for (mask,sign),ref in zip(expected,refs):
                err.append(abs(sign*float(v.expectation_value(QPauli(qlabel(n,0,mask))).real)-ref))
            if self.reference_random is not None:
                init=self.init
                if initial!=list(range(n)):
                    v0=np.empty(1<<n,complex)
                    for x,amp in enumerate(self.init.data):
                        y=sum(1<<initial[i] for i in range(n) if x>>i&1)
                        v0[y]=amp
                    init=Statevector(v0)
                v=init.evolve(compiled)
                for (mask,sign),ref in zip(expected,rrefs):
                    err.append(abs(sign*float(v.expectation_value(QPauli(qlabel(n,0,mask))).real)-ref))
        else:
            q=compiled.copy()
            for i,(mask,sign) in enumerate(expected):q.save_expectation_value(QPauli(qlabel(n,0,mask)),list(range(n)),label=f"p{i}")
            res=self.sim.run(q).result();assert res.success
            for i,((mask,sign),ref) in enumerate(zip(expected,refs)):
                err.append(abs(sign*float(res.data(0)[f"p{i}"])-ref))
        runtime=time.perf_counter()-t
        max_error=max(err,default=0.)
        m.update(route=route,group=list(group),readout_gates=len(chart.gates),local_readout=chart.local_only,
                 compile_seconds=compile_seconds,validation_seconds=runtime,verified_products=len(err),
                 max_error=max_error,verified=max_error<1e-7,
                 initial_layout=initial,final_layout=layout)
        if not m["verified"]:
            raise AssertionError((route,group,n,max_error))
        self.cache[key]=m
        return m
    def aggregate(self,groups,route_choices,objective):
        picked=[]
        for g in groups:
            opts=[self.run(g,r) for r in route_choices]
            picked.append(min(opts,key=lambda m:plan_score(m,objective)))
        return {**plan_metrics(picked),"routes":[v["route"] for v in picked],"groups":[list(g) for g in groups]}
    def panel(self):
        conventional=("full","wire_cone","operator_cone")
        singles=[];groups=tuple((i,) for i in range(len(self.obs)))
        for g in groups:
            opts=[self.run(g,r) for r in conventional]
            slice_=self.run(g,"r21_slice")
            res={"observable":list(self.obs[g[0]]),"slice":slice_}
            for obj in ("cx","depth"):
                base=min(opts,key=lambda m:plan_score(m,obj))
                # Primary axis, not lexicographic tiebreaker, defines strict win.
                metric="cx" if obj=="cx" else "max_depth"
                d=slice_[metric]-base[metric]
                res[obj]={"base":base,"outcome":"win" if d<0 else "tie" if d==0 else "loss"}
            singles.append(res)
        grouping={"qwc":group_observables(self.obs),"commuting":group_observables(self.obs,commuting=True)}
        joint={}
        for objective in ("cx","depth"):
            base=[self.aggregate(g,conventional,objective) for g in grouping.values()]
            new=[self.aggregate(g,(*conventional,"r22_joint"),objective) for g in grouping.values()]
            basebest=min(base,key=lambda p:plan_score(p,objective))
            r21=self.aggregate(groups,("r21_slice",),objective)
            newbest=min(new+[r21],key=lambda p:plan_score(p,objective))
            matched=select_resource_plan(basebest,new+[r21],objective=objective)
            pareto=select_resource_plan(basebest,new+[r21],objective=objective,strict_pareto=True)
            metric="cx" if objective=="cx" else "max_depth"
            delta=newbest[metric]-basebest[metric]
            joint[objective]={"conventional":basebest,"r21_repeated":r21,"r22_joint_portfolio":newbest,
                              "outcome":"win" if delta<0 else "tie" if delta==0 else "loss",
                              "all_conventional":base,"all_joint":new,
                              "r22_matched_settings":matched,"r22_strict_pareto":pareto,
                              "matched_outcome":"win" if matched[metric]<basebest[metric] else "tie",
                              "pareto_outcome":"win" if pareto[metric]<basebest[metric] else "tie"}
        return singles,joint
    def certify(self):
        # Same fixed modest budget and tolerance, including hard cases.
        vals=[]
        for i,(x,z) in enumerate(self.obs):
            _,ref,_=self.references((i,))
            r=expectation(self.compiled,x,z,max_terms=512,tolerance=1e-6)
            # The binary64 external oracle is numerical, not a proof of
            # correctness at sub-ulp scales. Allow its stated numerical tolerance.
            ok=r["lower"]-2e-8<=ref[0]<=r["upper"]+2e-8
            if not ok:raise AssertionError(("certified mismatch",self.n,i,r,ref))
            vals.append({"observable":[x,z],"admitted":r["admitted"],"diameter":r["diameter"],
                         "peak_retained":r["peak_retained"],"reference":ref[0],"verified":ok})
        return vals

def noise_panel():
    """Matched-setting synthetic gate-local noise, no encoded QEC claim."""
    out=[]
    for name,n,seed in (("GHZ",6,SEED+1100),("Grover",4,SEED+1101),
                        ("QAOA",6,SEED+1102),("random_clifford_t",6,SEED+1103),
                        ("hardware_ansatz",6,SEED+1104)):
        qc=family(name,n,seed);obs=targets(qc.num_qubits,seed)
        case=Case(qc,obs,seed)
        _,joint=case.panel()
        plans={"strong_conventional":joint["cx"]["conventional"],
               "r21_repeated":joint["cx"]["r21_repeated"],
               "r22_matched":joint["cx"]["r22_matched_settings"],
               "r22_pareto":joint["cx"]["r22_strict_pareto"]}
        profiles=[]
        for p in (0.,.001,.005):
            noise=NoiseModel()
            if p:
                noise.add_all_qubit_quantum_error(depolarizing_error(p,2),["cx"])
                noise.add_all_qubit_quantum_error(depolarizing_error(p/10,1),["rz","sx","x"])
            sim=AerSimulator(method="density_matrix",noise_model=noise,max_parallel_threads=1)
            arms={}
            for arm,plan in plans.items():
                values={}
                for group,route in zip(plan["groups"],plan["routes"]):
                    circ,expected,refs=case.artifacts[(tuple(group),route)]
                    q=circ.copy()
                    for i,k in enumerate(group):
                        mask,sgn=expected[(1<<i)-1]
                        q.save_expectation_value(QPauli(qlabel(case.n,0,mask)),list(range(case.n)),label=f"o{k}")
                    res=sim.run(q).result();assert res.success
                    for i,k in enumerate(group):
                        mask,sgn=expected[(1<<i)-1]
                        ref=refs[(1<<i)-1]
                        measured=sgn*float(res.data(0)[f"o{k}"])
                        values[k]={"reference":ref,"measured":measured,"absolute_error":abs(ref-measured)}
                assert sorted(values)==list(range(len(obs)))
                mae=sum(v["absolute_error"] for v in values.values())/len(values)
                if p==0:assert mae<1e-8
                arms[arm]={"mean_absolute_error":mae,"values":values,"cx":plan["cx"],"settings":plan["settings"]}
            profiles.append({"cx_depolarizing_probability":p,"single_qubit_probability":p/10,"arms":arms})
        out.append({"family":name,"wires":case.n,"profiles":profiles})
        print("noise",name,"p=.005",[(k,v["mean_absolute_error"]) for k,v in profiles[-1]["arms"].items()],flush=True)
    return {"scope":"unencoded homogeneous depolarizing channel after each compiled gate, including RZ; ideal measurement; exact density-matrix numerical model, not physical hardware or encoded QEC",
            "rows":out}


def outside():
    rejected=[]
    for op in (("MEASURE",0),("RESET",0),("KERR",0,.1)):
        try:compile_continuous(2,[op])
        except ValueError:rejected.append(op[0])
        else:raise AssertionError("unsupported operation admitted")
    c=QuantumCircuit(2);c.h(1)
    p=compile_continuous(2,primitive(c))
    sl=observable_slice(p,0,1)
    assert not sl["rotations"] and sl["readout"]==(0,1)
    from axiom_gtc.coherent_phase_geometry import CoherentInterferometer
    cv_rejected=[]
    for op in (("KERR",1,.2),("SQUEEZE",1,.2),("ARBITRARY_FOCK_STATE",1,3)):
        try:CoherentInterferometer().apply([op])
        except ValueError:cv_rejected.append(op[0])
        else:raise AssertionError("unsupported oscillator operation admitted")
    return {"rejected":rejected,"coherent_family_rejected":cv_rejected,"whole_state_counterexample":
            "H on an unobserved wire is removed for Z on another wire; full-state overlap squared equals 1/2, not equality",
            "whole_state_overlap_squared":.5}

def specs():
    # 10 distinct static families, 2 independent seeds per family; add
    # 64-wire structured instances and deep dense negative cases.
    sizes={"GHZ":8,"QFT":6,"QAOA":8,"hardware_ansatz":8,"random_clifford_t":8,
           "Grover":4,"coherent_repetition":10,"mixed_radix_arithmetic":8,
           "spin_dynamics":8,"dense_noncommuting":8}
    out=[]
    for k,(f,n) in enumerate(sizes.items()):
        for j in range(2):out.append((f,n,SEED+97*k+j))
    out += [("GHZ",64,SEED+1001),("spin_dynamics",64,SEED+1002),
            ("dense_noncommuting",12,SEED+1003),("hardware_ansatz",12,SEED+1004)]
    return out

def run_case(name,n,seed,line=False):
    q=family(name,n,seed);obs=targets(q.num_qubits,seed)
    t=time.perf_counter();case=Case(q,obs,seed,line=line)
    single,joint=case.panel();cert=case.certify()
    return {"family":name,"input_wires":q.num_qubits,"seed":seed,"line":line,
            "original_ops":len(q.data),"primitive_ops":len(case.primitive),
            "observables":[list(p) for p in obs],"single":single,"joint":joint,"certified_observables":cert,
            "all_routes":list(case.cache.values()),"elapsed":time.perf_counter()-t}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--start",type=int,default=0);parser.add_argument("--limit",type=int)
    parser.add_argument("--skip-line",action="store_true");parser.add_argument("--noise-panel",action="store_true");args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    data={"versions":{"qiskit":qiskit.__version__,"aer":qiskit_aer.__version__,"numpy":np.__version__},
          "basis":BASIS,"primary_scope":"selected observable joint distributions, not universal full-state equality",
          "cases":[],"unsupported":outside()}
    for i,(name,n,seed) in enumerate(specs()):
        if i<args.start:continue
        if args.limit is not None and i>=args.limit:break
        row=run_case(name,n,seed);data["cases"].append(row)
        print(i,name,n,"single CX",collections.Counter(s["cx"]["outcome"] for s in row["single"]),
              "joint CX",row["joint"]["cx"]["outcome"],"seconds",round(row["elapsed"],2),flush=True)
        args.out.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    if not args.skip_line:
        data["line_cases"]=[]
        for name,n,seed in (("QFT",6,SEED+1010),("QAOA",6,SEED+1011)):
            data["line_cases"].append(run_case(name,n,seed,line=True))
        args.out.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    if args.noise_panel:
        data["noise_panel"]=noise_panel()
        args.out.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
if __name__=="__main__":main()
