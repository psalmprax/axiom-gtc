"""Finite group-algebra CSS code construction and low-weight certificates.

Commuting translates on a finite abelian group yield sparse X/Z checks.
This is a classical construction/search; no hardware or quantum advantage
is assumed. Every admitted code has independently checked CSS/logical pairs.
"""
from itertools import combinations
from functools import lru_cache
from random import Random
from dataclasses import dataclass
from .multi_css_sector import MultiCSSCode


def reduce_word(x,basis):
    while x:
        p=x.bit_length()-1
        if p not in basis:return x
        x^=basis[p]
    return 0


def insert(x,basis):
    x=reduce_word(x,basis)
    if not x:return False
    basis[x.bit_length()-1]=x;return True


def independent_rows(rows):
    b={};out=[]
    for x in sorted(rows,key=lambda x:(x.bit_count(),x)):
        if insert(x,b):out.append(x)
    return tuple(out)


def span_basis(rows):
    b={}
    for x in rows:insert(x,b)
    return b


def nullspace(rows,n):
    b=span_basis(rows);out=[]
    for q in range(n):
        if q in b:continue
        x=1<<q
        for p,row in sorted(b.items()):
            if (x&row).bit_count()&1:x^=1<<p
        if any((x&r).bit_count()&1 for r in rows):raise AssertionError("nullspace")
        out.append(x)
    return tuple(out)


def css_from_rows(n,sx,sz,*,code_type=MultiCSSCode):
    sx=independent_rows(sx);sz=independent_rows(sz)
    if any((x&z).bit_count()&1 for x in sx for z in sz):raise ValueError("noncommuting CSS rows")
    k=n-len(sx)-len(sz)
    if not 1<=k<=16:raise ValueError("logical dimension")
    def complement(stabilizers,checks):
        b=span_basis(stabilizers);out=[]
        for x in nullspace(checks,n):
            if insert(x,b):out.append(x)
        if len(out)!=k:raise AssertionError("quotient dimension")
        return tuple(out)
    lx=complement(sx,sz);z0=complement(sz,sx)
    # Row-reduce the logical pairing matrix. Right half becomes inverse,
    # whose columns produce the physically paired Z representatives.
    mat=[sum(((x&z).bit_count()&1)<<j for j,z in enumerate(z0))|(1<<(k+i)) for i,x in enumerate(lx)]
    for j in range(k):
        a=next((i for i in range(j,k) if mat[i]>>j&1),None)
        if a is None:raise AssertionError("degenerate logical pairing")
        mat[j],mat[a]=mat[a],mat[j]
        for i in range(k):
            if i!=j and mat[i]>>j&1:mat[i]^=mat[j]
    lz=[]
    for j in range(k):
        v=0
        for i,z in enumerate(z0):
            if mat[i]>>(k+j)&1:v^=z
        lz.append(v)
    return code_type(n,sx,sz,lx,tuple(lz))


@lru_cache(maxsize=32)
def group_tables(l,m):
    if l<1 or m<1 or not 1<=l*m<=72:raise ValueError("group order")
    n=l*m
    add=tuple(tuple(((i//m+j//m)%l)*m+(i%m+j%m)%m for j in range(n)) for i in range(n))
    neg=tuple((-(i//m)%l)*m+(-(i%m)%m) for i in range(n))
    return add,neg


def support(mask):
    while mask:
        q=(mask&-mask).bit_length()-1;mask&=mask-1;yield q


def convolution(a,b,l,m):
    add,_=group_tables(l,m);out=0
    for i in support(a):
        for j in support(b):out^=1<<add[i][j]
    return out


def translates(a,l,m,transpose=False):
    add,neg=group_tables(l,m);sites=tuple(neg[j] if transpose else j for j in support(a))
    return tuple(sum(1<<add[i][j] for j in sites) for i in range(l*m))


def bicycle_rows(l,m,a,b,n=64):
    size=l*m
    if not 0<a<1<<size or not 0<b<1<<size or 2*size>n:raise ValueError("bicycle domain")
    A=translates(a,l,m);B=translates(b,l,m);AT=translates(a,l,m,True);BT=translates(b,l,m,True)
    sx=independent_rows(tuple(x|(y<<size) for x,y in zip(A,B)))
    sz=independent_rows(tuple(x|(y<<size) for x,y in zip(BT,AT)))
    # Optional fixed |0> spectators are explicit physical checks.
    sz=sz+tuple(1<<q for q in range(2*size,n))
    return sx,sz


def bicycle_code(l,m,a,b,n=64):
    return css_from_rows(n,*bicycle_rows(l,m,a,b,n))


def syndrome_columns(rows,n):
    return tuple(sum(((r>>q)&1)<<i for i,r in enumerate(rows)) for q in range(n))


def distance_certificate(stabilizers,checks,n,half=2):
    """Exact existence/nonexistence of a nontrivial logical word <=2*half.

    Every weight <=2h word is XOR of two weight <=h words. Equal syndrome
    buckets are compared modulo stabilizer span; one representative per
    bucket suffices to prove absence of a nontrivial quotient difference.
    If a collision is found, the witness gives an upper bound; when none
    is found the lower bound is exactly 2h+1.
    """
    if half not in (1,2,3,4):raise ValueError("distance cap")
    cols=syndrome_columns(checks,n);b=span_basis(stabilizers);seen={0:0};count=1;witness=None
    for w in range(1,half+1):
        for sites in combinations(range(n),w):
            syn=mask=0
            for q in sites:syn^=cols[q];mask|=1<<q
            count+=1
            if syn not in seen:seen[syn]=mask;continue
            v=mask^seen[syn]
            if v and reduce_word(v,b):
                if witness is None or (v.bit_count(),v)<(witness.bit_count(),witness):witness=v
    return {'half':half,'enumerated':count,'syndromes':len(seen),'lower':2*half+1 if witness is None else None,
            'upper':None if witness is None else witness.bit_count(),'witness':witness}


def exact_distance_through(stabilizers,checks,n,max_weight=6):
    """Certify successive distance bounds, with direct weight-odd witness check.

    Returned lower/upper are equal when the found witness matches the
    independently exhausted lower weights; otherwise retain an interval.
    """
    prior=1;receipts=[]
    for h in range(1,max_weight//2+1):
        r=distance_certificate(stabilizers,checks,n,h);receipts.append(r)
        if r['witness'] is None:prior=2*h+1;continue
        # The minimum witness may be either 2h-1 or 2h. Explicitly
        # exhaust odd weight using a h/(h-1) syndrome join rather than
        # assume the witness from arbitrary representatives is minimal.
        cols=syndrome_columns(checks,n);b=span_basis(stabilizers);seen={}
        for w in range(h):
            for sites in combinations(range(n),w):
                s=v=0
                for q in sites:s^=cols[q];v|=1<<q
                old=seen.get(s)
                if old is None:seen[s]=v
        witness=None
        for sites in combinations(range(n),h):
            s=v=0
            for q in sites:s^=cols[q];v|=1<<q
            if s in seen:
                u=v^seen[s]
                if u and reduce_word(u,b):
                    witness=u;break
        if witness is not None:
            return {'lower':prior,'upper':witness.bit_count(),'witness':witness,'receipts':receipts}
        return {'lower':2*h,'upper':r['upper'],'witness':r['witness'],'receipts':receipts}
    return {'lower':prior,'upper':None,'witness':None,'receipts':receipts}


def low_weight_basis(rows,*,passes=3):
    """Span-preserving pair exchange; deterministic independent minimum
    choice over the explicitly inspected pair-XOR pool, not global optimum."""
    original=tuple(rows);current=independent_rows(original)
    for _ in range(passes):
        pool=set(current)
        pool.update(a^b for a,b in combinations(current,2) if a^b)
        nxt=independent_rows(tuple(pool))
        if sum(x.bit_count() for x in nxt)>=sum(x.bit_count() for x in current):break
        current=nxt
    if len(current)!=len(original) or any(reduce_word(x,span_basis(original)) for x in current):raise AssertionError("basis span")
    return current


def build_sparse_model(code,*,width=20,seeds=(7,16),axes='ZX',guard=False):
    from .selective_cat_spacetime_qec import temporal_base,fast_groups
    from .streamed_information_qec import candidate_probes,select_probes,aggregate_mechanisms
    from .confirmed_information_qec import ConfirmationMAP,ConfirmedInformationCircuit
    from .information_css_schedule import event_signatures,R10_TRAIN_PROFILES
    from .spacetime_information_qec import SpacetimeDecoder
    base=temporal_base(code,fast_groups(code,axes),width,seeds);events=event_signatures(base)
    probes=candidate_probes(code,width,*seeds);actions,table=select_probes(base,events,probes,R10_TRAIN_PROFILES)
    confirm={a:probes[a] for a in ('Z','X','ZX')}
    decoder=ConfirmationMAP(base,events,probes,actions,table,confirm,policy='adaptive')
    m=ConfirmedInformationCircuit(base,probes,confirm,actions,decoder)
    return m,events


def span_coordinates(word,rows):
    """Unique coefficient mask in an independent GF(2) generator basis."""
    b={}
    for i,r in enumerate(rows):
        v=r;c=1<<i
        while v:
            p=v.bit_length()-1
            if p not in b:b[p]=(v,c);break
            v^=b[p][0];c^=b[p][1]
        if not v:raise ValueError("dependent basis")
    v=word;c=0
    while v:
        p=v.bit_length()-1
        if p not in b:raise ValueError("outside generator span")
        v^=b[p][0];c^=b[p][1]
    return c


@dataclass(frozen=True)
class ParityProbe:
    schedule:object
    syndrome_mask:int
    positions:tuple=()  # not a basis single-check; guard separately if desired
    def observe(self,joint):
        return (joint&self.syndrome_mask).bit_count()&1


def direct_parity_probe(code,axis,row,coefficient):
    from .noisy_flagged_css import PhysicalFlagSchedule
    n=code.n;raw=[[{'kind':'PREP_'+axis,'wires':[n]}]]
    if axis=='Z':wires=lambda q:[q,n]
    else:wires=lambda q:[n,q]
    raw.extend([[{'kind':'CX','wires':wires(q)}] for q in support(row)])
    raw.append([{'kind':'MEAS_'+axis,'wires':[n],'outcome':0}])
    s=PhysicalFlagSchedule(code,raw,max_wire=n+1,obs_limit=1,correlated=True)
    s.ideal_certificate(((0,row) if axis=='Z' else (row,0),))
    return ParityProbe(s,coefficient)


def richer_probe_pool(code,events,original_translate_rows=None,limit=24):
    """Find cheap redundant stabilizer parities separating modeled classes.

    Selection uses only the dev-profile ambiguity mass from the base
    circuit. A product parity is measured physically, not inferred from
    an unavailable terminal syndrome.
    """
    from .information_css_schedule import R10_TRAIN_PROFILES,domain_size
    from collections import defaultdict,Counter
    groups=defaultdict(set);mass=Counter();weights={k:sum(p[k]/(1-p[k])/domain_size(k) for p in R10_TRAIN_PROFILES) for k in ('cnot','prep','readout','idle','correlated_idle')}
    for e in events:
        if e.history:groups[e.history].add(e.joint);mass[e.history]+=weights[e.kind]
    # One representative class per history is enough to prioritize
    # candidates that separate at least one potentially confusing class.
    diff=Counter()
    for h,js in groups.items():
        ref=min(js)
        for j in js:
            v=(j^ref)&((1<<(len(code.sx)+len(code.sz)))-1)
            if v:diff[v]+=mass[h]/max(1,len(js)-1)
    candidates=[]
    for axis,rows,extra in [('Z',code.sz,() if original_translate_rows is None else original_translate_rows[1]),
                            ('X',code.sx,() if original_translate_rows is None else original_translate_rows[0])]:
        offset=0 if axis=='Z' else len(code.sz)
        pool=set(extra)
        pool.update(a^b for a,b in combinations(rows,2) if a^b)
        pool-=set(rows)
        for row in sorted(pool,key=lambda x:(x.bit_count(),x)):
            if not row or row.bit_count()>max(10,max(x.bit_count() for x in rows)+2):continue
            co=span_coordinates(row,rows)<<offset
            score=sum(w for v,w in diff.items() if (v&co).bit_count()&1)/(row.bit_count()+2)
            if score:candidates.append((score,axis,row,co))
    candidates.sort(key=lambda t:(-t[0],t[2].bit_count(),t[2]))
    out={};records=[]
    # Ensure both axes have an opportunity, rather than all choices in one.
    take=[]
    for axis in ('Z','X'):take.extend([r for r in candidates if r[1]==axis][:limit//2])
    for i,(score,axis,row,co) in enumerate(take):
        name='P'+axis+str(i);out[name]=direct_parity_probe(code,axis,row,co)
        records.append({'name':name,'axis':axis,'row':row,'coefficient':co,'check_weight':row.bit_count(),'development_score':score})
    return out,records


def build_rich_sparse_model(code,seeds=(3,9),axes='ZX',limit=24,original_translate_rows=None):
    from .selective_cat_spacetime_qec import temporal_base,fast_groups
    from .streamed_information_qec import candidate_probes,select_probes
    from .confirmed_information_qec import ConfirmationMAP,ConfirmedInformationCircuit
    from .information_css_schedule import event_signatures,R10_TRAIN_PROFILES
    base=temporal_base(code,fast_groups(code,axes),20,seeds);events=event_signatures(base)
    probes=candidate_probes(code,20,*seeds);extra,receipt=richer_probe_pool(code,events,original_translate_rows,limit)
    probes.update(extra);actions,table=select_probes(base,events,probes,R10_TRAIN_PROFILES)
    confirm={a:probes[a] for a in ('Z','X','ZX')}
    m=ConfirmedInformationCircuit(base,probes,confirm,actions,ConfirmationMAP(base,events,probes,actions,table,confirm,policy='adaptive'))
    return m,events,receipt


@dataclass(frozen=True)
class RedundantResponse:
    primary_bits:int
    coefficients:tuple
    def __call__(self,joint):
        h=joint&((1<<self.primary_bits)-1)
        for i,v in enumerate(self.coefficients):
            h|=((joint&v).bit_count()&1)<<(self.primary_bits+i)
        return h


def redundant_base(code,extras,*,seeds=(3,9),axes='ZX',tail=False):
    """Actual low-weight redundant check extraction with canonical primary
    readouts and explicitly derived extra syndrome parity coordinates."""
    from types import SimpleNamespace
    from .streamed_information_qec import group_ticks
    from .noisy_flagged_css import PhysicalFlagSchedule
    from .selective_cat_spacetime_qec import canonical_primary
    ns=len(code.sx)+len(code.sz);primary=list(canonical_primary(code));raw=[];coeff=[]
    for axis,row in extras:
        co=span_coordinates(row,code.sz if axis=='Z' else code.sx)<<(0 if axis=='Z' else len(code.sz))
        coeff.append(co);primary.append((0,row) if axis=='Z' else (row,0))
    def emit(axis,rows,slots,seed):
        # Scheduling uses only the supplied row masks and physical width;
        # the actual circuit is verified against the original independent code.
        fake=SimpleNamespace(n=code.n,sz=tuple(rows) if axis=='Z' else (),sx=tuple(rows) if axis=='X' else ())
        ticks,_=group_ticks(fake,axis,tuple(range(len(rows))),20,seed)
        raw.extend([[{**e,**({'outcome':slots[e['outcome']]} if 'outcome' in e else {})} for e in t] for t in ticks])
    for axis in axes:
        rows=list(code.sz if axis=='Z' else code.sx);offset=0 if axis=='Z' else len(code.sz);slots=list(range(offset,offset+len(rows)))
        if not tail:
            for i,(a,row) in enumerate(extras):
                if a==axis:rows.append(row);slots.append(ns+i)
        emit(axis,rows,slots,seeds[0 if axis=='Z' else 1])
    if tail:
        for axis in axes:
            items=[(i,r) for i,(a,r) in enumerate(extras) if a==axis]
            if items:emit(axis,[r for i,r in items],[ns+i for i,r in items],seeds[0 if axis=='Z' else 1])
    s=PhysicalFlagSchedule(code,raw,max_wire=code.n+20,obs_limit=len(primary),correlated=True)
    s.ideal_certificate(tuple(primary))
    return s,RedundantResponse(ns,tuple(coeff))


def build_redundant_model(code,extras,*,seeds=(3,9),axes='ZX',tail=False):
    from .streamed_information_qec import candidate_probes,select_probes
    from .confirmed_information_qec import ConfirmationMAP,ConfirmedInformationCircuit
    from .information_css_schedule import event_signatures,R10_TRAIN_PROFILES
    base,response=redundant_base(code,extras,seeds=seeds,axes=axes,tail=tail);ev=event_signatures(base)
    probes=candidate_probes(code,20,*seeds);a,t=select_probes(base,ev,probes,R10_TRAIN_PROFILES)
    conf={k:probes[k] for k in ('Z','X','ZX')}
    m=ConfirmedInformationCircuit(base,probes,conf,a,ConfirmationMAP(base,ev,probes,a,t,conf,policy='adaptive'))
    return m,ev,response


# Frozen development-selected recipes; no general simulator defaults change.
R16_RECIPES={'risk': {'group': (1, 31), 'a': 19712, 'b': 269501440, 'seeds': (3, 9), 'axes': 'ZX', 'gates': 402}, 'full64': {'group': (1, 32), 'a': 2281701920, 'b': 2424635970, 'seeds': (3, 9), 'axes': 'ZX', 'gates': 536}, 'distance': {'group': (4, 8), 'a': 268501412, 'b': 3217412, 'seeds': (3, 9), 'axes': 'ZX', 'gates': 624}, 'redundant': {'group': (1, 31), 'a': 19712, 'b': 269501440, 'seeds': (3, 9), 'axes': 'ZX', 'gates': 402, 'extras': (('Z', 2594073396239147009), ('Z', 9248423309784254472), ('Z', 1801439853666633728), ('Z', 4613251724059222144), ('X', 2449975859486916608), ('X', 1224987929743458304), ('X', 2344123880944435200), ('X', 2314999742049891328)), 'tail': False}}


def guard_sparse_model(model,events):
    """Apply the R15 selective physical verification to active basis probes."""
    from .selective_cat_spacetime_qec import select_guarded_probe_names,HeraldedProbeSchedule,HeraldedProbe
    from .streamed_information_qec import aggregate_mechanisms
    from .confirmed_information_qec import ConfirmationMAP,ConfirmedInformationCircuit
    names,_=select_guarded_probe_names(model,events,64);probes=dict(model.probes);effective={};info={}
    for a in names:
        pos=probes[a].positions[0];axis='Z' if pos<len(model.code.sz) else 'X';i=pos if axis=='Z' else pos-len(model.code.sz)
        s=HeraldedProbeSchedule(model.code,axis,i,17);ev,n=s.effective_events();effective[a]=aggregate_mechanisms(ev)
        probes[a]=HeraldedProbe(s,(pos,))
        info[a]={'ticks':len(s.ticks),'cnot':s.counts['cnot'],'rejected_singletons':n}
    d=ConfirmationMAP(model.base,events,probes,model.actions,model.decoder.one_table,model.confirmations,policy='adaptive');d.pg.update(effective)
    return ConfirmedInformationCircuit(model.base,probes,model.confirmations,model.actions,d),effective,info


def sparse_geometry_spacetime_circuit(recipe='redundant',*,beam=128):
    """Opt-in actual R16 circuit with independently certified CSS geometry.

    The redundant recipe uses 62 active group-algebra coordinates and two
    explicitly measured fixed-state spectators. The full64/distance recipes
    use all 64 coordinates. Code distances and circuit-noise tradeoffs differ.
    """
    from .selective_cat_spacetime_qec import SelectiveSpacetimeCircuit
    from .spacetime_information_qec import SpacetimeDecoder
    if recipe not in R16_RECIPES:raise ValueError("unvalidated sparse recipe")
    r=R16_RECIPES[recipe];c=bicycle_code(*r['group'],r['a'],r['b'])
    c=css_from_rows(64,low_weight_basis(c.sx),low_weight_basis(c.sz))
    if c.k!=12 or sum(x.bit_count() for x in c.sx+c.sz)!=r['gates']:raise AssertionError("frozen sparse geometry")
    response=None
    if 'extras' in r:m,events,response=build_redundant_model(c,r['extras'],seeds=r['seeds'],axes=r['axes'],tail=r['tail'])
    else:m,events=build_sparse_model(c,seeds=r['seeds'],axes=r['axes'])
    m,effective,_=guard_sparse_model(m,events)
    d=SpacetimeDecoder(m,beam=beam,incoming_response=response);d.pg.update(effective)
    return SelectiveSpacetimeCircuit(m,d)
