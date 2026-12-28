"""Known three-bit repetition-code logical rotations under biased gate noise.
Independent density propagation with noisy extraction, syndrome readout,
conditional recovery and decoding. Not novel QEC or physical hardware."""
import argparse,json
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit.quantum_info import Operator
from axiom_gtc.continuous_heisenberg import PhaseAngle
from axiom_gtc.full_unitary_portfolio import full_unitary_candidates
from benchmark_joint_observable_r22 import gate_program,BASIS
N=5;M=1<<N;idx=np.arange(M)
def compile_native(q):
    return transpile(q,basis_gates=BASIS,optimization_level=3,seed_transpiler=23123)
def count(q):
    c=dict(q.count_ops());return {"cx":c.get("cx",0),"depth":q.depth(),"gates":sum(c.values()),"counts":c}
def x_error(rho,q,p):
    if not p:return rho
    j=idx^(1<<q)
    return (1-p)*rho+p*rho[np.ix_(j,j)]
def execute(rho,qc,p):
    for inst in qc.data:
        sub=QuantumCircuit(N);w=[qc.find_bit(q).index for q in inst.qubits]
        sub.append(inst.operation,w);u=Operator(sub).data
        rho=u@rho@u.conj().T
        for bit in w:
            rho=x_error(rho,bit,p if len(w)==2 else p/10)
    if qc.layout is not None and list(qc.layout.final_index_layout(filter_ancillas=True))!=list(range(N)):
        raise ValueError("unexpected physical output permutation")
    return rho
def pre(theta,phi):
    q=QuantumCircuit(N);q.ry(theta,0);q.rz(phi,0);q.cx(0,1);q.cx(0,2);return compile_native(q)
def extraction():
    q=QuantumCircuit(N);q.cx(0,3);q.cx(1,3);q.cx(1,4);q.cx(2,4);return compile_native(q)
def decode():
    q=QuantumCircuit(N);q.cx(0,2);q.cx(0,1);return compile_native(q)
def extract_recover(rho,p):
    rho=execute(rho,extraction(),p)
    mixed={}
    for true in range(4):
        sel=((idx>>3)&3)==true
        rr=sel[:,None]*rho*sel[None,:]
        for got in range(4):
            h=(true^got).bit_count()
            weight=p**h*(1-p)**(2-h)
            if weight:mixed[got]=mixed.get(got,0)+weight*rr
    out=np.zeros_like(rho)
    for syndrome,rr in mixed.items():
        bit={1:0,3:1,2:2}.get(syndrome)
        if bit is not None:
            q=QuantumCircuit(N);q.x(bit);rr=execute(rr,compile_native(q),p)
        out+=rr
    return execute(out,decode(),p)
def fidelity(rho,ref):
    reduced=np.zeros((2,2),complex)
    for k in range(M//2):
        j=2*k;reduced+=rho[j:j+2,j:j+2]
    return float(np.vdot(ref,reduced@ref).real)
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);a=parser.parse_args()
    logical=[];physical=[]
    for j in range(12):
        kind=j%3;ang=.19+.037*j
        x,z=((7,0),(7,1),(0,1))[kind]
        physical.append(("R",x,z,PhaseAngle.radians(ang)))
        logical.append((kind,ang))
    baseline=compile_native(gate_program(N,physical))
    plans=full_unitary_candidates(N,physical,windows=(8,16,32))
    candidates={k:compile_native(gate_program(N,v["program"])) for k,v in plans.items()}
    chosen=min(candidates,key=lambda k:(count(candidates[k])["cx"],count(candidates[k])["depth"],count(candidates[k])["gates"]))
    optimized=candidates[chosen]
    print("counts",count(baseline),chosen,count(optimized),flush=True)
    u,v=Operator(baseline).data,Operator(optimized).data
    phase=np.vdot(u,v);unitary_err=float(np.max(abs(v-u*phase/abs(phase))))
    assert unitary_err<1e-9
    rows=[]
    for p in (0.,.0001,.001,.005):
        vals=[]
        for theta,phi in ((.3,.5),(.9,-.4),(1.6,.7),(2.3,-1.1)):
            q=QuantumCircuit(1);q.ry(theta,0);q.rz(phi,0)
            for k,ang in logical:getattr(q,("rx","ry","rz")[k])(ang,0)
            ref=Operator(q).data[:,0]
            rho=np.zeros((M,M),complex);rho[0,0]=1.
            rho=execute(rho,pre(theta,phi),p)
            vals.append({name:fidelity(extract_recover(execute(rho,arm,p),p),ref)
                         for name,arm in (("conventional",baseline),("compact",optimized))})
        print(p,vals,flush=True)
        if p==0:assert min(min(v.values()) for v in vals)>1-1e-8
        rows.append({"p_cx_and_readout_bit_flip":p,"p_single_qubit_bit_flip":p/10,"fidelities":vals,
                     "mean":{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}})
    data={"scope":"known repetition code; biased independent X faults on every native active gate, measurement readout flips, noisy conditional X correction and decode; ideal initial |00000>; not physical QEC or universal FT",
          "baseline":count(baseline),"candidate":count(optimized),"chosen":chosen,"full_unitary_max_error":unitary_err,
          "all_candidates":{k:count(q) for k,q in candidates.items()},"rows":rows}
    a.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
