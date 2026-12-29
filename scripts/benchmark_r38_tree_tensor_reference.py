"""Independent exact (untruncated) tree-bond message reference.

Every controlled gate is a rank-2 sum of direct 2x2 matrix products.
Contract each physical-site ket/bra timeline with child-edge messages.
No Pauli-flow factors, affine chart or candidate answer participates.
"""
import argparse,json,math,os,subprocess,sys,time
from pathlib import Path
import numpy as np
import opt_einsum as oe
from benchmark_r38_pauli_flow import fixture
from benchmark_r38_gate_tensor_reference import I,X,Y,Z,matrix

P0=np.diag([1.,0.]);P1=np.diag([0.,1.])
def one(n,gates,obs):
    x,z=obs;neighbors=[set() for _ in range(n)];site=[[] for _ in range(n)];edges={};idx=0
    def alloc():
        nonlocal idx
        q=idx;idx+=1;return q
    def add(args,a,s):args.extend((a,list(s)))
    for g in gates:
        op,*w=g
        if op in ("CX","CZ"):
            a,b=w;edge=tuple(sorted((a,b)));neighbors[a].add(b);neighbors[b].add(a)
            k,bk=alloc(),alloc();edges.setdefault(edge,[]).extend((k,bk))
            site[a].append((np.stack((P0,P1),axis=0),k,bk))
            site[b].append((np.stack((I,X if op=="CX" else Z),axis=0),k,bk))
        else:
            mat,(q,)=matrix(g);site[q].append((mat,None,None))
    if len(edges)!=n-1:raise ValueError("not a tree")
    reached=set();peak=work=0
    def rec(q,parent):
        nonlocal peak,work
        if q in reached:raise ValueError("cycle")
        reached.add(q);args=[]
        for child in sorted(neighbors[q]):
            if child==parent:continue
            val,labels=rec(child,q);add(args,val,labels)
        ket,bra=alloc(),alloc();add(args,np.array([1.,0.]),[ket]);add(args,np.array([1.,0.]),[bra])
        for mat,k,bk in site[q]:
            kn,bn=alloc(),alloc()
            if k is None:
                add(args,mat,[kn,ket]);add(args,mat.conj(),[bn,bra])
            else:
                add(args,mat,[k,kn,ket]);add(args,mat.conj(),[bk,bn,bra])
            ket,bra=kn,bn
        add(args,(I,X,Z,Y)[((x>>q)&1)+2*((z>>q)&1)],[bra,ket])
        labels=[] if parent is None else edges[tuple(sorted((q,parent)))]
        args.append(labels)
        path,info=oe.contract_path(*args,optimize="greedy",memory_limit=1<<20)
        if info.largest_intermediate>1<<20 or info.opt_cost>1_000_000_000:raise MemoryError("tree message cap")
        peak=max(peak,int(info.largest_intermediate));work+=int(info.opt_cost)
        if work>1_000_000_000:raise MemoryError("tree work cap")
        return oe.contract(*args,optimize=path),labels
    value,_=rec(min(range(n),key=lambda q:(len(neighbors[q]),q)),None)
    if len(reached)!=n:raise ValueError("disconnected")
    v=complex(value)
    if abs(v.imag)>1e-8:raise ArithmeticError("non-real independent reference")
    return v.real,peak,work
def child(seed):
    f=fixture(seed);start=time.perf_counter();rows=[]
    for obs in f["obs"]:
        try:
            v,peak,work=one(f["n"],f["ops"],obs)
            rows.append(dict(status="ok",value=v,peak=peak,work=work))
        except (MemoryError,ValueError) as exc:rows.append(dict(status="refused",reason=str(exc)))
    return dict(status="ok" if all(r["status"]=="ok" for r in rows) else "refused",
                seconds=time.perf_counter()-start,admitted=sum(r["status"]=="ok" for r in rows),rows=rows)
def main(path):
    out=[]
    for seed in list(range(38000,38006))+list(range(38100,38106))+list(range(38200,38206)):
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
