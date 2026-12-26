"""Generate equational proof terms for arbitrary groups from explicit axioms."""
import argparse,hashlib,json,random
from pathlib import Path
M=lambda a,b:("m",a,b)
V=lambda a:("v",a)
E="e"
def mul(t):return isinstance(t,tuple) and t[0]=="m"
def inverse(a,b):return (isinstance(a,str) and a!="e" and b==V(a)) or (isinstance(b,str) and b!="e" and a==V(b))
def render(t):
    if isinstance(t,str):return t
    if t[0]=="v":return f"(inv {render(t[1])})"
    return f"(op {render(t[1])} {render(t[2])})"
def local(t):
    if not mul(t):return None
    a,b=t[1:]
    if a==E:return b,f"(left_id {render(b)})"
    if b==E:return a,f"(right_id {render(a)})"
    if inverse(a,b):
        if isinstance(a,str):return E,f"(right_inv {render(a)})"
        return E,f"(left_inv {render(b)})"
    if mul(a):
        u,v=a[1:];return M(u,M(v,b)),f"(assoc {render(u)} {render(v)} {render(b)})"
    if mul(b) and inverse(a,b[1]):
        v,w=b[1:]
        cancel=f"(right_inv {render(a)})" if isinstance(a,str) else f"(left_inv {render(v)})"
        proof=f"(Eq.trans (Eq.symm (assoc {render(a)} {render(v)} {render(w)})) (Eq.trans (congrArg (fun z => op z {render(w)}) {cancel}) (left_id {render(w)})))"
        return w,proof
    return None

def replace(t,path,value):
    if not path:return value
    j=path[0];items=list(t);items[j]=replace(items[j],path[1:],value);return tuple(items)
def find(t,path=()):
    r=local(t)
    if r:return path,*r
    if mul(t):
        for j in (1,2):
            u=find(t[j],path+(j,))
            if u:return u
    return None
def normalize(t):
    original=t;proofs=[];trace=[]
    for _ in range(512):
        r=find(t)
        if r is None:break
        path,u,p=r
        if path:p=f"(congrArg (fun z => {render(replace(t,path,'z'))}) {p})"
        before=t;t=replace(t,path,u);proofs.append(p);trace.append((before,t,p))
    else:raise ValueError("rewrite cap")
    proof=f"(Eq.refl {render(t)})"
    for p in reversed(proofs):proof=f"(Eq.trans {p} {proof})"
    return t,proof,len(proofs),trace

def reduced_word(t):
    if t==E:return []
    if isinstance(t,str):return [t]
    if t[0]=="v":return ["-"+t[1]]
    out=[]
    for x in reduced_word(t[1])+reduced_word(t[2]):
        if out and (out[-1]=="-"+x or x=="-"+out[-1]):out.pop()
        else:out.append(x)
    return out

def cases():
    rng=random.Random(261262);out=[]
    def randomtree(tokens):
        if len(tokens)==1:return tokens[0]
        k=rng.randrange(1,len(tokens));return M(randomtree(tokens[:k]),randomtree(tokens[k:]))
    for size in (3,5,8,12):
        for _ in range(24):
            word=[rng.choice(["a","b","c",V("a"),V("b"),V("c")]) for j in range(size)]
            copies=[]
            for _ in range(2):
                w=word.copy()
                for j in range(3):
                    atom=rng.choice(["a","b","c"]);i=rng.randrange(len(w)+1)
                    w[i:i]=[atom,V(atom)] if rng.randrange(2) else [V(atom),atom]
                    w.insert(rng.randrange(len(w)+1),E)
                copies.append(randomtree(w))
            out.append((size,*copies))
    return out

def run(path):
    lines=["set_option autoImplicit false","set_option linter.unusedVariables false","set_option warningAsError true","set_option maxRecDepth 2000"]
    stats={};steps=0
    args="(G : Type) (op : G → G → G) (e : G) (inv : G → G) (assoc : ∀ a b c, op (op a b) c = op a (op b c)) (left_id : ∀ a, op e a = a) (right_id : ∀ a, op a e = a) (left_inv : ∀ a, op (inv a) a = e) (right_inv : ∀ a, op a (inv a) = e) (a b c : G)"
    for i,(size,a,b) in enumerate(cases()):
        u,p,n,tr1=normalize(a);v,q,m,tr2=normalize(b)
        assert reduced_word(a)==reduced_word(b) and u==v
        lines.append(f"theorem group_rewrite_{i} {args} : {render(a)} = {render(b)} := (Eq.trans {p} (Eq.symm {q}))")
        stats[str(size)]=stats.get(str(size),0)+1;steps+=n+m
    path.write_text("\n".join(lines)+"\n")
    return {"scope":"General group equality from explicit universally quantified multiplication/identity/inverse hypotheses. Deterministic symbolic rewriting, independent reduced-word check, explicit congruence and transitivity terms exported to Lean; not neural generation or arbitrary group theorem discovery. Variables and group type arbitrary, hypotheses stated in each theorem, no global axioms.","theorems":sum(stats.values()),"by_base_word_length":stats,"rewrite_steps":steps,"lean_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);a.add_argument("--lean-out",type=Path,required=True);v=a.parse_args()
    v.out.write_text(json.dumps(run(v.lean_out),indent=2)+"\n")
