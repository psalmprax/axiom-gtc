"""Reproducible external BB reference circuits, not third-party hardware data.

Published Bravyi et al. (Nature 627, 778–782, 2024) parameters and
seven-entangling-layer order, independently synthesized into physical
operations. Wide masks intentionally use the scalar exact-int route.
"""
from dataclasses import dataclass,field
from .css_code_sector import rank,parity,columns,byte_tables,dense_signature
from .sparse_geometry_qec import css_from_rows,group_tables,translates,span_coordinates,RedundantResponse
from .noisy_flagged_css import PhysicalFlagSchedule
from .selective_cat_spacetime_qec import canonical_primary


@dataclass(frozen=True)
class WideReferenceCSSCode:
    """Scalar exact-int reference geometry; intentionally not a MultiCSSCode.

    Keeps the original 64-bit/native APIs and their source-hashed benchmark
    receipts unchanged. Only the schedule/frame/quotient reference interface
    is implemented; no full 72/144-data statevector or native claim.
    """
    n:int
    sx:tuple
    sz:tuple
    lx:tuple
    lz:tuple
    _tabs:tuple=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if type(self.n) is not int or self.n not in (72,144):raise ValueError("reference width")
        for key in ('sx','sz','lx','lz'):
            vals=tuple(getattr(self,key))
            if any(type(v) is not int or not 0<v<1<<self.n for v in vals):raise ValueError("reference mask")
            object.__setattr__(self,key,vals)
        if self.k!=12 or len(self.lz)!=12 or len(self.sx)+len(self.sz)+self.k!=self.n:raise ValueError("reference k")
        if rank(self.sx)!=len(self.sx) or rank(self.sz)!=len(self.sz):raise ValueError("dependent checks")
        if any(parity(x,z) for x in self.sx for z in (*self.sz,*self.lz)) or any(parity(x,z) for x in self.lx for z in self.sz):raise ValueError("noncommuting check")
        if any(parity(x,z)!=(i==j) for i,x in enumerate(self.lx) for j,z in enumerate(self.lz)):raise ValueError("logical pairing")
        object.__setattr__(self,'_tabs',tuple(byte_tables(columns(rows,self.n)) for rows in (self.sz,self.sx,self.lz,self.lx)))

    @property
    def k(self):return len(self.lx)
    def mask(self,v):
        if type(v) is not int or not 0<=v<1<<self.n:raise ValueError("reference mask")
    def syndrome(self,x,z):
        self.mask(x);self.mask(z)
        return dense_signature(x,self._tabs[0]),dense_signature(z,self._tabs[1])
    def logical_masks(self,x,z):
        self.mask(x);self.mask(z)
        return dense_signature(x,self._tabs[2]),dense_signature(z,self._tabs[3])


def bb_reference(size=72):
    if size not in (72,144):raise ValueError("published BB reference size")
    l,m=size//12,6
    a,b=(3*m,1,2),(3,m,2*m)
    A=sum(1<<v for v in a);B=sum(1<<v for v in b)
    h=l*m
    sx=tuple(x|(y<<h) for x,y in zip(translates(A,l,m),translates(B,l,m)))
    sz=tuple(x|(y<<h) for x,y in zip(translates(B,l,m,True),translates(A,l,m,True)))
    code=css_from_rows(size,sx,sz,code_type=WideReferenceCSSCode)
    if code.k!=12:raise AssertionError("published logical count")
    return code,sx,sz


def bb_native_extraction(size=72):
    """One isolated round of the published 7-CNOT-layer BB schedule.

    Two banks (one ancilla per original check); the isolated boundary prep
    and final read make 9 ticks. Consecutive rounds could overlap boundary
    read/prep (published steady state 8 ticks); not charged as 8 here.
    """
    c,sx,sz=bb_reference(size)
    h=size//2;l,m=size//12,6
    add,neg=group_tables(l,m)
    a,b=(3*m,1,2),(3,m,2*m)
    # Canonical independent measurements followed by all dependent rows.
    primary=list(canonical_primary(c));coeff=[];slots={}
    for axis,full,basis,offset in (('Z',sz,c.sz,0),('X',sx,c.sx,len(c.sz))):
        for i,row in enumerate(full):
            if row in basis:slots[axis,i]=offset+basis.index(row)
            else:
                slots[axis,i]=len(primary);primary.append((0,row) if axis=='Z' else (row,0))
                coeff.append(span_coordinates(row,basis)<<offset)
    # Each direction is one translation permutation; opposite-axis
    # directions use inverse shifts. Order follows the public construction.
    def anc(axis,i):return size+i+(h if axis=='X' else 0)
    def data(axis,i,d):
        terms=a+b if axis=='X' else b+a
        s=terms[d] if axis=='X' else neg[terms[d]]
        return add[i][s]+(h if d>=3 else 0)
    def prep(axis):return [{'kind':'PREP_'+axis,'wires':[anc(axis,i)]} for i in range(h)]
    def read(axis):return [{'kind':'MEAS_'+axis,'wires':[anc(axis,i)],'outcome':slots[axis,i]} for i in range(h)]
    def cnots(axis,d):
        return [{'kind':'CX','wires':[anc(axis,i),data(axis,i,d)] if axis=='X' else [data(axis,i,d),anc(axis,i)]} for i in range(h)]
    X=(None,1,4,3,5,0,2);Z=(3,5,0,1,2,4,None)
    raw=[prep('Z')]
    for t,(x,z) in enumerate(zip(X,Z)):
        row=prep('X') if t==0 else read('Z') if t==6 else []
        if x is not None:row+=cnots('X',x)
        if z is not None:row+=cnots('Z',z)
        raw.append(row)
    raw.append(read('X'))
    schedule=PhysicalFlagSchedule(c,raw,max_wire=2*size,obs_limit=len(primary),correlated=True)
    certificate=schedule.ideal_certificate(tuple(primary))
    return schedule,RedundantResponse(len(c.sx)+len(c.sz),tuple(coeff)),certificate


SHEAR_RECIPES={'shear8':{'group':(4,8),'a':142869504,'b':164100},
               'shear10':{'group':(4,8),'a':268501412,'b':164100}}

# R17's exact second-shear minimizers with X/Z distance 8.
# They are alternative physical coordinate geometries, not novel-code claims.
R18_SHEAR_ALTERNATIVES={f'shearalt{i}':{'group':(4,8),'a':a,'b':164100}
                        for i,a in enumerate((542724,2097921,16785456,33755136,806354946,1073774664,2218786944))}

def translation_parallel_extraction(recipe='distance',*,ancillas=28,redundant=False,seed=0,direction_order=None):
    """Simultaneous translated CSS checks in batches, with exact pullbacks.

    Split the A directions into two parts. X traverses A_early, B,
    A_late; Z traverses A_late, B, A_early (using inverse translations).
    For any shared X/Z check pair the two complementary data crossings
    are ordered identically relative to the check controls, cancelling
    ancilla coupling in GF(2). Independent batches preserve that property.
    The circuit is admitted only after exact operator and input replay tests.
    """
    from .sparse_geometry_qec import R16_RECIPES,bicycle_code,support
    from random import Random
    if recipe not in ('risk','distance',*SHEAR_RECIPES,*R18_SHEAR_ALTERNATIVES):raise ValueError("supported translate bases")
    if not 2<=ancillas<=64:raise ValueError("ancilla budget")
    r=R18_SHEAR_ALTERNATIVES.get(recipe,SHEAR_RECIPES.get(recipe,R16_RECIPES.get(recipe)));l,m=r['group'];h=l*m
    a,b=tuple(support(r['a'])),tuple(support(r['b']))
    code=bicycle_code(l,m,r['a'],r['b']);n=code.n;add,neg=group_tables(l,m)
    # Code basis is a subset of translates; optional redundant original checks.
    fullx=tuple(x|(y<<h) for x,y in zip(translates(r['a'],l,m),translates(r['b'],l,m)))
    fullz=tuple(x|(y<<h) for x,y in zip(translates(r['b'],l,m,True),translates(r['a'],l,m,True)))
    primary=list(canonical_primary(code));coeff=[];slots={};chosen={}
    rng=Random(seed);a=list(a);b=list(b);rng.shuffle(a);rng.shuffle(b)
    for axis,full,basis,offset in (('Z',fullz,code.sz,0),('X',fullx,code.sx,len(code.sz))):
        ids=[i for i,row in enumerate(full) if row in basis or redundant]
        rng.shuffle(ids);chosen[axis]=ids
        for i in ids:
            row=full[i]
            if row in basis:slots[axis,i]=offset+basis.index(row)
            else:
                slots[axis,i]=len(primary);primary.append((0,row) if axis=='Z' else (row,0))
                coeff.append(span_coordinates(row,basis)<<offset)
    # All supported recipes have even |A|. Splitting evenly means
    # every time slot has disjoint left/right data blocks.
    if len(a)%2:raise ValueError("uneven translation split")
    s=len(a)//2
    xp=[(0,v) for v in a[:s]]+[(1,v) for v in b]+[(0,v) for v in a[s:]]
    zp=[(1,neg[v]) for v in a[s:]]+[(0,neg[v]) for v in b]+[(1,neg[v]) for v in a[:s]]
    if direction_order is not None:
        xo,zo=direction_order
        xo=[tuple(v) for v in xo];zo=[tuple(v) for v in zo]
        if sorted(xo)!=sorted(xp) or sorted(zo)!=sorted(zp) or any(x[0]==z[0] for x,z in zip(xo,zo)):
            raise ValueError("invalid translation direction permutation")
        xp,zp=xo,zo
    raw=[]
    # Balanced axis capacities; partitions chosen without held-out data.
    zx=ancillas//2;xx=ancillas-zx
    for start in range(max((len(chosen['Z'])+zx-1)//zx,(len(chosen['X'])+xx-1)//xx)):
        zids=chosen['Z'][start*zx:(start+1)*zx];xids=chosen['X'][start*xx:(start+1)*xx]
        banks={'Z':[(i,n+j) for j,i in enumerate(zids)],'X':[(i,n+zx+j) for j,i in enumerate(xids)]}
        raw.append([{'kind':'PREP_'+axis,'wires':[q]} for axis,bk in banks.items() for _,q in bk])
        for (xh,xd),(zh,zd) in zip(xp,zp):
            row=[]
            for i,q in banks['X']:row.append({'kind':'CX','wires':[q,xh*h+add[i][xd]]})
            for i,q in banks['Z']:row.append({'kind':'CX','wires':[zh*h+add[i][zd],q]})
            if row:raw.append(row)
        raw.append([{'kind':'MEAS_'+axis,'wires':[q],'outcome':slots[axis,i]} for axis,bk in banks.items() for i,q in bk])
    # Explicit spectator Z checks, no unmodeled wires.
    for i,row in enumerate(code.sz):
        if row.bit_count()==1 and row.bit_length()>2*h:
            q=row.bit_length()-1
            raw.extend([[{'kind':'PREP_Z','wires':[n]}],[{'kind':'CX','wires':[q,n]}],[{'kind':'MEAS_Z','wires':[n],'outcome':i}]])
    circuit=PhysicalFlagSchedule(code,raw,max_wire=n+ancillas,obs_limit=len(primary),correlated=True)
    certificate=circuit.ideal_certificate(tuple(primary))
    return circuit,RedundantResponse(len(code.sx)+len(code.sz),tuple(coeff)),certificate


def adaptive_translation_model(base,response=None,*,beam=128):
    """Same observed-only branch search/verification for all reference designs."""
    from .streamed_information_qec import candidate_probes,select_probes
    from .information_css_schedule import event_signatures,R10_TRAIN_PROFILES
    from .confirmed_information_qec import ConfirmationMAP,ConfirmedInformationCircuit
    from .sparse_geometry_qec import guard_sparse_model
    from .spacetime_information_qec import SpacetimeDecoder
    c=base.code;ev=event_signatures(base);probes=candidate_probes(c,20,3,9)
    actions,table=select_probes(base,ev,probes,R10_TRAIN_PROFILES)
    conf={a:probes[a] for a in ('Z','X','ZX')}
    m=ConfirmedInformationCircuit(base,probes,conf,actions,ConfirmationMAP(base,ev,probes,actions,table,conf))
    m,ef,guard=guard_sparse_model(m,ev)
    filt=SpacetimeDecoder(m,beam=beam,incoming_response=response);filt.pg.update(ef)
    return m,filt,guard


def parallel_geometry_spacetime_circuit(*,recipe='distance',ancillas=28,redundant=False,beam=128,seed=0):
    """Opt-in R17 translated dual-axis memory circuit; previous defaults frozen."""
    from .selective_cat_spacetime_qec import SelectiveSpacetimeCircuit
    if ancillas<20:raise ValueError("adaptive runtime needs a 20-ancilla probe budget")
    base,response,_=translation_parallel_extraction(recipe,ancillas=ancillas,redundant=redundant,seed=seed)
    model,filt,_=adaptive_translation_model(base,response,beam=beam)
    return SelectiveSpacetimeCircuit(model,filt)


R18_CROSS2_ORDER=(((1,17),(0,18),(1,2),(0,10),(1,15),(0,23),(0,27),(1,8)),
                  ((0,24),(1,13),(0,25),(1,17),(0,6),(1,30),(1,22),(0,23)))

def fault_aware_parallel_geometry(*,variant='seed1',beam=128):
    """Opt-in R18 128-wire sheared geometry and fault-aware direction order.

    This is the adaptive low-noise path, not the offline BP+OSD memory
    decoder or physical fault-tolerant logical instruction stack.
    """
    from .selective_cat_spacetime_qec import SelectiveSpacetimeCircuit
    if variant not in ('seed1','cross2'):raise ValueError("R18 variant")
    base,r,_=translation_parallel_extraction('shear8',ancillas=64,redundant=True,
                         seed=1 if variant=='seed1' else 0,direction_order=R18_CROSS2_ORDER if variant=='cross2' else None)
    model,filt,_=adaptive_translation_model(base,r,beam=beam)
    return SelectiveSpacetimeCircuit(model,filt)
