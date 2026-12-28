"""Experimental, exact monomial reversible compiler for Z/(2**a*q), q odd.

Binary/qubit-only encoding (invalid upper digit values are preserved as a
separate invariant subspace). All public circuits return to binary coordinates.
No hardware qutrits, physical fault tolerance or general QFT advantage claimed.
"""
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import product


@dataclass(frozen=True)
class Gate:
    kind: str
    wires: tuple[int, ...]

    @property
    def nonlinear(self):
        return self.kind in ("CCX", "CCZ")


@dataclass(frozen=True)
class Operation:
    # add: controlled +2**index; residue: phase -1 iff x % q == index;
    # low_phase: phase -1 iff low bit index=1 AND x % q == residue.
    # binary_phase: phase -1 iff bit index of the ordinary encoding is 1.
    kind: str
    index: int
    control: int = 0


@lru_cache(maxsize=3)
def _exact_high_synthesis(w):
    """Shortest proxy-cost gate sequences for all odd moduli on <=3 bits.

    Search the complete high-digit permutation group with controlled X,
    controlled CX and controlled CCX generators, including negative controls.
    We price their exact qubit-gate decompositions before the search.
    """
    size=1<<w
    start=tuple(range(size))
    targets={tuple((x+k)%q if x<q else x for x in range(size))
             for q in range((size>>1)+1,size,2) for k in range(1,q)}
    generators=[]
    for t in range(w):
        others=[i for i in range(w) if i!=t]
        for modes in product((-1,0,1),repeat=len(others)):
            controls=tuple((i,m) for i,m in zip(others,modes) if m>=0)
            k=len(controls)
            price=(1,7,21)[k]+2*sum(m==0 for _,m in controls)
            perm=tuple(x^(1<<t) if all((x>>i&1)==m for i,m in controls)
                       else x for x in range(size))
            generators.append((perm,price,t,controls))
    dist={start:0}
    parents={}
    queue=[(0,start)]
    found={}
    while queue and targets:
        cost,u=heappop(queue)
        if dist[u]!=cost:
            continue
        if u in targets:
            targets.remove(u)
            current=u
            path=[]
            while current!=start:
                current,gi=parents[current]
                _,_,t,cs=generators[gi]
                path.append((t,cs))
            found[u]=tuple(path[::-1])
        for gi,(perm,price,_,_) in enumerate(generators):
            v=tuple(perm[x] for x in u)
            new=cost+price
            if new<dist.get(v,10**18):
                dist[v]=new
                parents[v]=(u,gi)
                heappush(queue,(new,v))
    assert not targets
    return found


class MixedRadixCompiler:
    def __init__(self, a, q, controls):
        if not (isinstance(a, int) and 1 <= a <= 62 and
                isinstance(q, int) and 3 <= q <= 15 and q % 2 and
                isinstance(controls, int) and 1 <= controls <= 16):
            raise ValueError("require 1<=a<=62, odd 3<=q<=15, 1<=controls<=16")
        self.a, self.q, self.controls = a, q, controls
        self.w = (q - 1).bit_length()
        self.n = a + self.w
        self.modulus = (1 << a) * q
        self.inv = pow(1 << a, -1, q)
        self.high = tuple(range(a, self.n))
        self.base = self.n + controls
        self.carry = tuple(range(self.base, self.base+a))
        self.work = tuple(range(self.base+a, self.base+a+self.w))
        self.width = self.base + a + self.w

    @staticmethod
    def _x(t):
        return Gate("X", (t,))

    @staticmethod
    def _toggle(cs, t):
        assert len(cs) <= 2 and t not in cs
        return Gate(("X", "CX", "CCX")[len(cs)], (*cs, t))

    def _mcx(self, cs, t, work):
        cs = tuple(cs)
        assert len(set(cs+(t,))) == len(cs)+1
        if len(cs) <= 2:
            return [self._toggle(cs,t)]
        need = len(cs)-2
        w = tuple(work[:need])
        assert len(w)==need and not set(w)&set(cs+(t,))
        compute = [self._toggle(cs[:2],w[0])]
        for j in range(1,need):
            compute.append(self._toggle((w[j-1],cs[j+1]),w[j]))
        return compute+[self._toggle((w[-1],cs[-1]),t)]+compute[::-1]

    def _mphase(self, cs):
        cs=tuple(cs)
        if len(cs)<=3:
            return [Gate(("","Z","CZ","CCZ")[len(cs)],cs)]
        anc=self.work[-1]
        compute=self._mcx(cs[:-1],anc,self.carry+self.work[:-1])
        return compute+[Gate("CZ",(anc,cs[-1]))]+compute[::-1]

    def _adjacent_swap(self, x, y, control):
        diff=x^y
        assert diff and not diff&(diff-1)
        bit=diff.bit_length()-1
        rest=tuple(self.high[i] for i in range(self.w) if i!=bit)
        neg=tuple(self.high[i] for i in range(self.w) if i!=bit and not(x>>i&1))
        flips=[self._x(t) for t in neg]
        cs=rest+(() if control is None else (control,))
        return flips+self._mcx(cs,self.high[bit],self.work)+flips[::-1]

    def _swap(self, x, y, control):
        # A Gray path realizes a transposition while restoring all intermediate states.
        points=[x]
        for j in range(self.w):
            if (x^y)>>j&1:
                points.append(points[-1]^(1<<j))
        edges=[self._adjacent_swap(x,y,control) for x,y in zip(points,points[1:])]
        return [g for e in edges+edges[-2::-1] for g in e]

    def _high_add(self, k, control):
        return list(self._high_add_mod(k%self.q,control))

    @lru_cache(maxsize=1024)
    def _high_add_mod(self, k, control):
        if not k:
            return ()
        seen=set()
        gates=[]
        for x in range(self.q):
            if x in seen:
                continue
            cycle=[]
            y=x
            while y not in seen:
                cycle.append(y);seen.add(y);y=(y+k)%self.q
            for y in cycle[1:]:
                gates.extend(self._swap(x,y,control))
        gray=cancel_gates(gates)
        if control is None or self.w>3:
            return gray
        target=tuple((x+k)%self.q if x<self.q else x for x in range(1<<self.w))
        path=_exact_high_synthesis(self.w)[target]
        exact=[]
        for t,cs in path:
            neg=[self._x(self.high[i]) for i,m in cs if m==0]
            wires=(control,)+tuple(self.high[i] for i,_ in cs)
            exact.extend(neg+self._mcx(wires,self.high[t],self.work)+neg[::-1])
        exact=cancel_gates(exact)
        return min((gray,exact),key=self.cost)

    @lru_cache(maxsize=32)
    def conversion(self):
        # n = lo + 2**a*h; store (lo, inv(2**a)*n mod q).
        return tuple(g for j in range(self.a)
                     for g in self._high_add(self.inv*(1<<j),j))

    def _add(self, j, ctrl, crt):
        if j<0 or j>self.a+self.w+16:
            raise ValueError("shift index out of supported range")
        if not 0<=ctrl<self.controls:
            raise ValueError("control index out of range")
        c=self.n+ctrl
        if j>=self.a:
            k=(self.inv*pow(2,j,self.q)) if crt else pow(2,j-self.a,self.q)
            return self._high_add(k,c)
        # Shared clean-carry chain, not a cascade of independently decomposed MCX gates.
        # Carry[i] = external control AND all lower bits of shifted slice.
        k=self.a-j
        count=k-1 if crt else k
        compute=[]
        for i in range(count):
            prev=c if i==0 else self.carry[i-1]
            compute.append(self._toggle((prev,j+i),self.carry[i]))
        high=self._high_add(self.inv*(1<<j) if crt else 1,
                            c if crt else self.carry[k-1])
        gates=compute+high
        if not crt:
            gates.append(compute[-1])
        for i in range(k-1,0,-1):
            gates.append(self._toggle((self.carry[i-1],),j+i))
            gates.append(compute[i-1])
        gates.append(self._toggle((c,),j))
        return gates

    @lru_cache(maxsize=256)
    def _binary_phase_anf(self, residue, extra):
        """Independent direct phase synthesis with exact Boolean ANF.
        Enumerated only on small registers; not used beyond 10 data bits.
        """
        if self.n>10:
            return None
        coeff=[int(x<self.modulus and x%self.q==residue and
                   (not extra or x>>extra[0]&1)) for x in range(1<<self.n)]
        for j in range(self.n):
            for x in range(1<<self.n):
                if x>>j&1:
                    coeff[x]^=coeff[x^(1<<j)]
        gates=[]
        if coeff[0]:
            gates.extend((Gate("Z",(0,)),self._x(0),Gate("Z",(0,)),self._x(0)))
        for mask in range(1,1<<self.n):
            if coeff[mask]:
                gates.extend(self._mphase(tuple(j for j in range(self.n) if mask>>j&1)))
        return cancel_gates(gates)

    def operation(self, op, crt):
        if op.kind=="add":
            return tuple(self._add(op.index,op.control,crt))
        if op.kind=="binary_phase":
            if not 0<=op.index<self.n:
                raise ValueError("binary bit out of range")
            phase=(Gate("Z",(op.index,)),)
            if not crt or op.index<self.a:
                return phase
            conv=self.conversion()
            return conv[::-1]+phase+conv
        if op.kind not in ("residue","low_phase"):
            raise ValueError("unknown operation")
        residue=op.index if op.kind=="residue" else op.control
        if not 0<=residue<self.q:
            raise ValueError("residue out of range")
        extra=()
        if op.kind=="low_phase":
            if not 0<=op.index<self.a:
                raise ValueError("low bit out of range")
            extra=(op.index,)
        target=(residue*self.inv)%self.q
        neg=[self._x(w) for i,w in enumerate(self.high) if not(target>>i&1)]
        phase=tuple(neg+self._mphase(self.high+extra)+neg[::-1])
        if crt:
            return phase
        conv=self.conversion()
        converted=conv+phase+conv[::-1]
        direct=self._binary_phase_anf(residue,extra)
        return min((converted,direct),key=self.cost) if direct is not None else converted

    @staticmethod
    def cost(gs):
        # Explicit proxy: standard exact CCX/CCZ = 7 T gates; other primitives
        # are Clifford. This score is not a hardware timing measurement.
        return sum(7 if g.nonlinear else 1 for g in gs)

    def compile(self, operations, route="adaptive"):
        ops=tuple(operations)
        conv=self.conversion()
        if route=="binary":
            raw=tuple(g for op in ops for g in self.operation(op,False))
        elif route=="crt":
            raw=conv+tuple(g for op in ops for g in self.operation(op,True))+conv[::-1]
        elif route=="adaptive":
            # DP over the two coordinate charts, paying every conversion.
            plans={False:(0,())}
            for op in ops:
                next_plans={}
                for dest in (False,True):
                    block=self.operation(op,dest)
                    candidates=[]
                    for src,(cost,gs) in plans.items():
                        change=() if src==dest else (conv if dest else conv[::-1])
                        new=change+block
                        candidates.append((cost+self.cost(new),gs+new))
                    next_plans[dest]=min(candidates,key=lambda x:x[0])
                plans=next_plans
            choices=[cancel_gates(gs+(conv[::-1] if chart else ()))
                     for chart,(_,gs) in plans.items()]
            choices += [self.compile(ops,"binary"), self.compile(ops,"crt")]
            return min(choices,key=lambda gs:(self.cost(gs),len(gs)))
        else:
            raise ValueError("unknown route")
        return cancel_gates(raw)

    def reference(self, state, operations):
        """Independent integer semantics, including invalid high-digit subspace."""
        x=state&((1<<self.n)-1)
        ctrl=state>>self.n
        s=1
        for op in operations:
            if op.kind=="add" and ctrl>>op.control&1:
                if x<self.modulus:
                    x=(x+(1<<op.index))%self.modulus
                else:
                    x=(x&~((1<<self.a)-1))|((x+(1<<op.index))&((1<<self.a)-1))
            elif op.kind=="binary_phase" and x>>op.index&1:
                s=-s
            elif op.kind=="residue" and x<self.modulus and x%self.q==op.index:
                s=-s
            elif (op.kind=="low_phase" and x<self.modulus and
                  x%self.q==op.control and x>>op.index&1):
                s=-s
        return (ctrl<<self.n)|x,s


def cancel_gates(gates):
    # Exact cancellation under conservative commutation (no target may
    # change another gate's control or phase predicate).
    def commute(a,b):
        at=a.wires[-1] if a.kind.endswith("X") else None
        bt=b.wires[-1] if b.kind.endswith("X") else None
        return (at is None or at not in b.wires) and (bt is None or bt not in a.wires)
    out=[]
    for g in gates:
        for i in range(len(out)-1,max(-1,len(out)-17),-1):
            if out[i]==g:
                del out[i]
                break
            if not commute(out[i],g):
                out.append(g)
                break
        else:
            out.append(g)
    return tuple(out)


def evaluate(gates, state):
    phase=1
    for g in gates:
        if g.kind.endswith("X"):
            *cs,t=g.wires
            if all(state>>c&1 for c in cs):
                state^=1<<t
        elif all(state>>c&1 for c in g.wires):
            phase=-phase
    return state,phase


def metrics(gates, input_wires):
    counts={k:0 for k in ("X","CX","CCX","Z","CZ","CCZ")}
    busy={}
    for g in gates:
        counts[g.kind]+=1
        tick=1+max((busy.get(q,0) for q in g.wires),default=0)
        for q in g.wires:
            busy[q]=tick
    scratch=len({q for q in busy if q>=input_wires})
    return {"gates":len(gates),"counts":counts,
            "toffoli_like":counts["CCX"]+counts["CCZ"],
            "t_count_proxy":7*(counts["CCX"]+counts["CCZ"]),
            "logical_depth":max(busy.values(),default=0),
            "scratch":scratch,"active_wires":input_wires+scratch,
            "score":MixedRadixCompiler.cost(gates)}

def packed_circuit(gates,input_wires):
    """Pack only actually used clean ancillas; input coordinates are fixed."""
    scratch=sorted({w for g in gates for w in g.wires if w>=input_wires})
    mapping={w:w for w in range(input_wires)}
    mapping.update({w:input_wires+i for i,w in enumerate(scratch)})
    return input_wires+len(scratch),tuple(Gate(g.kind,tuple(mapping[w] for w in g.wires)) for g in gates)
