"""Finite confinement and observed-only bounded Hamming-shadow control.

This is not Zhao et al.'s connected-region closeness-weight shadow
decoder. It deliberately tests a finite CSS surrogate with actual
physical Pauli syndrome extraction and correction noise.
"""
from itertools import combinations,product
from collections import Counter
from .independent_stim_memory import _check_masks

def measured_columns(schedule):
    checks=_check_masks(schedule);n=schedule.n
    x=[0]*n;z=[0]*n
    for j,(b,m) in checks.items():
        for q in range(n):
            if m>>q&1:
                if b=="Z":x[q]^=1<<j
                else:z[q]^=1<<j
    return tuple(x),tuple(z),checks

def encode(mask,cols):
    out=0
    while mask:
        q=mask&-mask;out^=cols[q.bit_length()-1];mask^=q
    return out

def confinement(schedule,radius=3):
    """Exact minimum support weight for each syndrome reachable <=radius.

    Every possible general Pauli of that support size is enumerated.
    First-seen weight is the reduced weight (minimum across same syndrome).
    """
    if radius not in (1,2,3):raise ValueError("finite radius cap")
    x,z,_=measured_columns(schedule);n=len(x);opts=tuple((a,b,a^b) for a,b in zip(x,z))
    seen={0};rows=[];num=1;wbest=0.;best=None
    for w in range(1,radius+1):
        hist=Counter();new=0;worst=0.;wit=None
        for sites in combinations(range(n),w):
            for ps in product(range(3),repeat=w):
                sy=0
                for q,p in zip(sites,ps):sy^=opts[q][p]
                num+=1
                if sy in seen:continue
                seen.add(sy);new+=1;h=sy.bit_count();hist[h]+=1
                ratio=w/h
                if ratio>worst:worst=ratio;wit={"sites":sites,"paulis":"".join("XZY"[p] for p in ps),"syndrome":sy,"weight":w,"syndrome_weight":h}
        if worst>wbest:wbest=worst;best=wit
        rows.append({"radius":w,"new_syndromes":new,"total_syndromes_including_zero":len(seen),
            "enumerated_patterns_including_zero":num,"syndrome_weight_histogram":dict(sorted(hist.items())),
            "kappa":wbest,"witness":best})
    return rows

class BoundedShadow:
    def __init__(self,schedule,radius=3,readout_radius=2):
        if radius not in (1,2,3) or readout_radius not in (0,1,2):raise ValueError("bounded radius")
        self.schedule=schedule;self.n=schedule.n;self.readout_radius=readout_radius
        self.xcols,self.zcols,checks=measured_columns(schedule)
        self.slots={axis:tuple(j for j,(b,m) in sorted(checks.items()) if b==("Z" if axis=="X" else "X")) for axis in ("X","Z")}
        self.table={}
        self.flips={}
        for axis,cols in (("X",self.xcols),("Z",self.zcols)):
            table={0:0}
            for w in range(1,radius+1):
                for sites in combinations(range(self.n),w):
                    sy=mask=0
                    for q in sites:sy^=cols[q];mask|=1<<q
                    table.setdefault(sy,mask)
            self.table[axis]=table
            self.flips[axis]=tuple(tuple(sum(1<<j for j in s) for s in combinations(self.slots[axis],w)) for w in range(readout_radius+1))
        self.axis_mask={a:sum(1<<j for j in slots) for a,slots in self.slots.items()}
    def decode_axis(self,y,axis):
        y&=self.axis_mask[axis];table=self.table[axis]
        for flips in self.flips[axis]:
            best=None
            for f in flips:
                a=table.get(y^f)
                if a is not None and (best is None or (a.bit_count(),a)<(best.bit_count(),best)):best=a
            if best is not None:return best,True
        return 0,False
    def decode(self,y):
        x,a=self.decode_axis(y,"X");z,b=self.decode_axis(y,"Z")
        return x,z,a and b
    def ideal(self,x,z):
        """Ideal terminal diagnostic, never used to choose noisy correction.

        Pure-axis radius-3 exact tables; unresolved if beyond lookup.
        """
        a=self.table["X"].get(encode(x,self.xcols));b=self.table["Z"].get(encode(z,self.zcols))
        if a is None or b is None:return {"resolved":False,"logical":None,"residual_split_weight":None}
        xx,zz=x^a,z^b
        sy=self.schedule.code.syndrome(xx,zz)
        if sy!=(0,0):raise ArithmeticError("ideal syndrome correction")
        logical=self.schedule.code.logical_masks(xx,zz)
        return {"resolved":True,"logical":bool(any(logical)),"residual_split_weight":(a|b).bit_count()}

def adversarial(shadow):
    n=shadow.n;m=shadow.schedule.obs_limit;cnt=Counter();worst=None
    controls=[(0,0)]+[(1<<q,0) for q in range(n)]+[(0,1<<q) for q in range(n)]+[(1<<q,1<<q) for q in range(n)]
    for x,z in controls:
        y0=encode(x,shadow.xcols)^encode(z,shadow.zcols)
        for f in (0,*(1<<j for j in range(m))):
            a,b,valid=shadow.decode(y0^f);r=shadow.ideal(x^a,z^b)
            cnt["cases"]+=1;cnt["decoder_abstains"]+=not valid
            if not r["resolved"]:cnt["unresolved"]+=1;continue
            cnt["confirmed_logical"]+=r["logical"]
            w=r["residual_split_weight"];cnt[f"residual_{w}"]+=1
            if worst is None or w>worst["residual_split_weight"]:
                worst={"x":x,"z":z,"readout_flip":f,"observed":y0^f,"correction_x":a,"correction_z":b,**r}
    return {"counts":dict(cnt),"worst_residual_witness":worst}

def cycle(schedule,shadow,x,z,rng,profile,repeats):
    if repeats not in (1,3):raise ValueError("repeat count")
    histories=[]
    for _ in range(repeats):
        out=schedule.execute(x,z,schedule.draw_faults(rng,profile));x,z=out.x,out.z;histories.append(out.history)
    y=histories[0] if repeats==1 else (histories[0]&histories[1])|(histories[0]&histories[2])|(histories[1]&histories[2])
    a,b,valid=shadow.decode(y)
    x^=a;z^=b
    # One physical recovery layer: applied nonidentity one-qubit Pauli
    # gates receive depolarizing p_cnot; remaining data receive idle noise.
    for q in range(schedule.n):
        p=profile["cnot"] if (a|b)>>q&1 else profile["idle"]
        if rng.random()<p:
            err=rng.randrange(1,4)
            if err&1:x^=1<<q
            if err&2:z^=1<<q
    return x,z,valid,(a|b).bit_count()
