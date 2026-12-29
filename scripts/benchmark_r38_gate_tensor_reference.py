"""Independent native-gate tensor contraction comparator (opt_einsum 3.4).

Uses explicit matrix entries on doubled ket/bra wires, not the candidate's
Pauli history factors or affine constraints. Backward wire support trims only
gates provably outside a coarse causal cone.
"""
import argparse,json,math,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import opt_einsum as oe
sys.setrecursionlimit(10000)
from benchmark_r38_pauli_flow import fixture

I=np.eye(2,dtype=complex);X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]],complex);Z=np.diag([1.,-1.]).astype(complex)
H=np.array([[1,1],[1,-1]],complex)/math.sqrt(2);S=np.diag([1.,1j]);SDG=S.conj()
CX=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],complex)
CZ=np.diag([1.,1.,1.,-1.]).astype(complex)
def matrix(g):
    op,*w=g
    if op in ("RX","RY","RZ"):
        return math.cos(w[1]/2)*I-1j*math.sin(w[1]/2)*{"RX":X,"RY":Y,"RZ":Z}[op],(w[0],)
    return {"CX":CX,"CZ":CZ,"H":H,"S":S,"SDG":SDG}[op],tuple(w)
def one(n,gates,obs):
    x,z=obs;active={j for j in range(n) if (x|z)>>j&1};keep=[]
    for op in reversed(gates):
        mat,sites=matrix(op)
        if active.intersection(sites):active.update(sites);keep.append((mat,sites))
    if not active:return 1.,0,0,0
    args=[];idx=0;ket={};bra={}
    def alloc():
        nonlocal idx
        q=idx;idx+=1;return q
    def add(a,s):args.extend((a,list(s)))
    for q in sorted(active):
        ket[q]=alloc();bra[q]=alloc();add(np.array([1.,0.]),[ket[q]]);add(np.array([1.,0.]),[bra[q]])
    for mat,sites in reversed(keep):
        ko=[alloc() for q in sites];bo=[alloc() for q in sites]
        add(mat.reshape((2,)*(2*len(sites))),ko+[ket[q] for q in sites])
        add(mat.conj().reshape((2,)*(2*len(sites))),bo+[bra[q] for q in sites])
        for q,a,b in zip(sites,ko,bo):ket[q]=a;bra[q]=b
    for q in sorted(active):
        mat=(I,X,Z,Y)[((x>>q)&1)+2*((z>>q)&1)]
        add(mat,[bra[q],ket[q]])
    args.append([])
    path,info=oe.contract_path(*args,optimize="greedy",memory_limit=1<<20)
    if info.largest_intermediate>1<<20 or info.opt_cost>1_000_000_000:
        raise MemoryError("independent tensor contraction cap")
    y=complex(oe.contract(*args,optimize=path))
    if abs(y.imag)>1e-8:raise ArithmeticError("non-real reference")
    return y.real,int(info.largest_intermediate),int(info.opt_cost),len(keep)
def child(seed):
    f=fixture(seed);start=time.perf_counter();rows=[]
    for obs in f["obs"]:
        try:
            v,peak,work,gates=one(f["n"],f["ops"],obs)
            rows.append(dict(status="ok",value=v,peak=peak,work=work,retained_gates=gates))
        except (MemoryError,ValueError) as exc:rows.append(dict(status="refused",reason=str(exc)))
    return dict(status="ok" if all(r["status"]=="ok" for r in rows) else "refused",
                seconds=time.perf_counter()-start,admitted=sum(r["status"]=="ok" for r in rows),rows=rows)
def main(path):
    out=[]
    for seed in list(range(38000,38012))+list(range(38100,38106)):
        try:
            r=subprocess.run([sys.executable,__file__,"--child",str(seed)],capture_output=True,text=True,timeout=20,
                env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"})
            v=json.loads(r.stdout) if r.returncode==0 else dict(status="failure",error=r.stderr[-200:].replace(str(Path.cwd()),"[checkout]"))
        except subprocess.TimeoutExpired:v=dict(status="timeout",cap_seconds=20)
        out.append(dict(seed=seed,**v));print(seed,v["status"],v.get("admitted"),v.get("seconds"),flush=True)
        path.write_text(json.dumps(dict(rows=out),indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--child",type=int);a=p.parse_args()
    if a.child is not None:
        try:print(json.dumps(child(a.child)))
        except Exception as exc:print(json.dumps(dict(status="failure",error=f"{type(exc).__name__}: {exc}")))
    else:main(a.out)
