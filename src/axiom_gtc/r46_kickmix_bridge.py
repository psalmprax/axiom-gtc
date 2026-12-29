"""Exact gate-IR to official Kickmix KMX/KMB bridge (research-only).

Input classical IDs are translated by a fixed offset. Parity gates have
literal GF(2) semantics; classical helpers are not quantum ancillas.
The bounded optional cache is valid only for matching source versions and
outside explicit conditions. All helper bits are cleared at output.
"""
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
import hashlib

def parity(xs):
    p=set()
    for x in xs:
        if type(x) is not int or x<0:raise ValueError("classical ID")
        p.symmetric_difference_update((x,))
    return tuple(sorted(p))

def quadratic(xs):
    p=set()
    for a,b in xs:
        if type(a) is not int or type(b) is not int or a<0 or b<0:raise ValueError("classical pair")
        p.symmetric_difference_update(((min(a,b),max(a,b)),))
    return tuple(sorted(p))

class Bridge:
    def __init__(self,width,policy="accumulate",cache_slots=64):
        if type(width) is not int or width<1:raise ValueError("width")
        if policy not in ("direct","accumulate","memo","memo_delta"):raise ValueError("policy")
        if type(cache_slots) is not int or not 1<=cache_slots<=4096:raise ValueError("cache")
        self.width=width;self.policy=policy;self.cache_slots=cache_slots if policy.startswith("memo") else 0
        self.offset=0 if policy=="direct" else 2+self.cache_slots
        self.cache=OrderedDict();self.gen=defaultdict(int);self.depth=0;self.helper_used=set()
        self.ir_counts=Counter();self.native_counts=Counter();self.max_input_bit=-1
        self.cache_hits=0;self.cache_misses=0;self.delta_reuses=0;self.delta_inverts_saved=0

    def c(self,b):
        if type(b) is not int or b<0:raise ValueError("classical ID")
        self.max_input_bit=max(self.max_input_bit,b)
        return b+self.offset

    def changed(self,b):
        self.gen[b]+=1

    def emit(self,op,*args,cond=None):
        self.native_counts[op]+=1
        line=" ".join((op,*map(str,args)))
        return line if cond is None else line+" if b"+str(cond)

    def store0(self,p):
        self.helper_used.add(p)
        return self.emit("BIT_STORE0",f"b{p}")

    def inc(self,p,b):
        return self.emit("BIT_INVERT",f"b{p}",cond=self.c(b))

    def pair_inc(self,p,a,b):
        yield self.emit("PUSH_CONDITION",cond=self.c(a))
        yield self.inc(p,b)
        yield self.emit("POP_CONDITION")

    def expression(self,p,kind,form):
        yield self.store0(p)
        if kind=="linear":
            for b in form:yield self.inc(p,b)
            return
        linear=[a for a,b in form if a==b];pairs=[(a,b) for a,b in form if a!=b]
        for b in linear:yield self.inc(p,b)
        # Factoring by the first or second variable groups shared AND terms.
        options=[]
        for reverse in (False,True):
            groups=defaultdict(list)
            for a,b in pairs:
                if reverse:a,b=b,a
                groups[a].append(b)
            cost=sum(3 if len(bs)==1 else len(bs)+4 for bs in groups.values())
            options.append((cost,reverse,groups))
        _,_,groups=min(options,key=lambda x:(x[0],x[1]))
        for a,bs in sorted(groups.items()):
            if len(bs)==1:yield from self.pair_inc(p,a,bs[0]);continue
            yield self.store0(1)
            for b in bs:yield self.inc(1,b)
            yield self.emit("PUSH_CONDITION",cond=self.c(a))
            yield self.emit("BIT_INVERT",f"b{p}",cond=1)
            yield self.emit("POP_CONDITION")

    def get_parity(self,kind,form):
        # Only unguarded computations enter the cache; a branch-only
        # computation cannot be reused outside that branch. The version
        # tuple captures both direct classical writes and HMR overwrites.
        p=0
        if self.policy.startswith("memo") and self.depth==0:
            flat=form if kind=="linear" else tuple(a for ab in form for a in ab)
            key=kind,form,tuple(self.gen[b] for b in sorted(set(flat)))
            if key in self.cache:
                self.cache_hits+=1;self.cache.move_to_end(key);return self.cache[key],()
            self.cache_misses+=1
            if len(self.cache)==self.cache_slots:
                _,p=self.cache.popitem(last=False)
            else:p=2+len(self.cache)
            best=None
            if self.policy=="memo_delta" and kind=="linear":
                a=set(form)
                for (other_kind,other,versions),slot in self.cache.items():
                    if other_kind!="linear" or tuple(self.gen[b] for b in other)!=versions:continue
                    delta=tuple(sorted(a.symmetric_difference(other)))
                    cost=1+len(delta)
                    if cost<len(form) and (best is None or (cost,slot)<(best[0],best[1])):best=cost,slot,delta
            self.cache[key]=p
            if best is not None:
                cost,slot,delta=best;self.delta_reuses+=1;self.delta_inverts_saved+=len(form)-cost
                def steps():
                    yield self.store0(p)
                    yield self.emit("BIT_INVERT",f"b{p}",cond=slot)
                    for b in delta:yield self.inc(p,b)
                return p,steps()
        return p,self.expression(p,kind,form)

    def lower(self,gates):
        arity={"X":1,"Z":1,"CX":2,"CZ":2,"CCX":3,"CCZ":3,"SWAP":2,"CSWAP":3,"NEG":0}
        for op,q,c in gates:
            q=tuple(q);c=tuple(c);self.ir_counts[op]+=1
            if any(type(x) is not int or not 0<=x<self.width for x in q) or len(set(q))!=len(q):raise ValueError("qubit operands")
            qs=tuple(f"q{x}" for x in q)
            if op in arity:
                if len(q)!=arity[op] or len(c)>1:raise ValueError("literal arity/guard")
                yield self.emit(op,*qs,cond=self.c(c[0]) if c else None);continue
            if op=="HMR":
                if len(q)!=1 or len(c)!=1:raise ValueError("HMR arity")
                yield self.emit("HMR",*qs,f"b{self.c(c[0])}");self.changed(c[0]);continue
            if op=="PUSH_CONDITION":
                if q or len(c)!=1:raise ValueError("push arity")
                yield self.emit(op,cond=self.c(c[0]));self.depth+=1;continue
            if op=="POP_CONDITION":
                if q or c or self.depth==0:raise ValueError("pop/guard underflow")
                yield self.emit(op);self.depth-=1;continue
            if op in ("BIT_STORE0","BIT_STORE1","BIT_INVERT"):
                if q or len(c) not in (1,2):raise ValueError("classical target/guard")
                yield self.emit(op,f"b{self.c(c[0])}",cond=self.c(c[1]) if len(c)==2 else None)
                self.changed(c[0]);continue
            if op not in ("PCX","PCZ","PZ","PCZB"):raise ValueError("unsupported opcode "+op)
            target="CX" if op=="PCX" else "Z" if op=="PZ" else "CZ"
            if len(q)!=arity[target]:raise ValueError("parity arity")
            kind="quadratic" if op=="PCZB" else "linear"
            form=quadratic(c) if kind=="quadratic" else parity(c)
            if not form:continue
            if kind=="linear" and (len(form)==1 or self.policy=="direct"):
                for b in form:yield self.emit(target,*qs,cond=self.c(b))
                continue
            if kind=="quadratic" and (self.policy=="direct" or len(form)==1):
                for a,b in form:
                    if a==b:yield self.emit(target,*qs,cond=self.c(a))
                    else:
                        yield self.emit("PUSH_CONDITION",cond=self.c(a))
                        yield self.emit(target,*qs,cond=self.c(b))
                        yield self.emit("POP_CONDITION")
                continue
            p,steps=self.get_parity(kind,form);yield from steps
            yield self.emit(target,*qs,cond=p)
        if self.depth:raise ValueError("unbalanced guard")
        for p in sorted(self.helper_used):yield self.store0(p)

    def receipt(self):
        return {"policy":self.policy,"quantum_width_declared":self.width,"classical_offset":self.offset,
            "cache_slots":self.cache_slots,"cache_hits":self.cache_hits,"cache_misses":self.cache_misses,
            "delta_reuses":self.delta_reuses,"delta_inverts_saved":self.delta_inverts_saved,
            "helper_bits_used":len(self.helper_used),"max_original_classical_id":self.max_input_bit,
            "ir_counts":dict(self.ir_counts),"native_counts":dict(self.native_counts),
            "native_instructions":sum(self.native_counts.values())}

def write_kmx(path,gates,width,policy="accumulate",cache_slots=64):
    """Stream native text to disk; no megagate list materialized."""
    builder=Bridge(width,policy,cache_slots);h=hashlib.sha256()
    with Path(path).open("wb") as f:
        for line in builder.lower(gates):
            data=(line+"\n").encode();f.write(data);h.update(data)
    return {**builder.receipt(),"kmx_sha256":h.hexdigest()}

def export_kmb(kmx,kmb):
    """Original Kickmix serialization and actual resource/reaction count."""
    import kickmix as km
    c=km.Circuit.from_file(str(kmx),format="kmx");c.to_file(str(kmb),format="kmb")
    stats=c.operation_statistics()
    with open(kmb,"rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    try:depth=c.reaction_depth();depth_error=None
    except MemoryError as e:depth=None;depth_error=str(e)
    return c,{"kmb_sha256":sha,"kmb_bytes":Path(kmb).stat().st_size,"qubits":c.num_qubits,
        "classical_bits":c.num_bits,"native_instructions":len(c),"toffoli_like":stats.num_toffoli_like,
        "native_counts":dict(stats),"reaction_depth":depth,"reaction_depth_error":depth_error}
