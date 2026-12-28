"""Install physically measured hook flags on a simultaneous CSS base.

A Z-check ancilla accumulates data parity and can spread Z backwards;
an X-check ancilla is its dual. A measured conjugate-basis flag brackets
that ancilla's data interactions. Full-weight ancilla preparation errors
before the bracket are stabilizers, not unmodeled data errors.
"""
from collections import Counter
from .noisy_flagged_css import PhysicalFlagSchedule
from .streamed_information_qec import quotient
from .information_css_schedule import event_signatures,domain_size

def choose_flags(s,count):
    c=s.code;read={o.wires[0]:(o.obs,o.basis) for o in s._ops if o.kind=='readout'}
    if not 0<=count<=len(read):raise ValueError("flag count")
    r1={0};r2={0};single=[]
    for q in range(c.n):
        for x,z in [(1<<q,0),(0,1<<q),(1<<q,1<<q)]:
            j=quotient(c,x,z);r1.add(j);single.append((q,j))
    r2.update(r1)
    for i,(q,j) in enumerate(single):
        for b,v in single[i+1:]:
            if q!=b:r2.add(j^v)
    score={q:[0.,0.,0.] for q in read}
    for e in event_signatures(s):
        if e.kind not in ('cnot','prep','idle'):continue
        op=s.locations[e.location]
        anc=[q for q in op.wires if q in read]
        if len(anc)!=1:continue
        v=score[anc[0]];w=1/domain_size(e.kind)
        v[0]+=w*(e.joint not in r2);v[1]+=w*(e.joint not in r1);v[2]+=w*((e.x|e.z).bit_count()>1)
    # Balance axes; retain score ledger so selection is independently visible.
    chosen=[]
    for axis,n in [('Z',count//2),('X',count-count//2)]:
        ids=[q for q,(o,b) in read.items() if b==axis]
        if n>len(ids):raise ValueError("axis flag budget")
        ids.sort(key=lambda q:(*[-x for x in score[q]],read[q][0]))
        chosen.extend(ids[:n])
    return tuple(sorted(chosen)),{str(read[q][0]):{'wire':q,'basis':read[q][1],'score':score[q],'selected':q in chosen} for q in read}

def flagged_parallel_base(base,response,count):
    c=base.code;n=c.n
    # This implementation is for one simultaneous measurement bank, not
    # reuse across multiple batches; verify every lifecycle explicitly.
    preps=[o for o in base.ticks[0] if o.kind=='prep'];reads=[o for o in base.ticks[-1] if o.kind=='readout']
    if len(preps)!=len(reads) or len(preps)!=sum(o.kind=='prep' for o in base._ops):raise ValueError("one simultaneous bank required")
    read={o.wires[0]:o for o in reads}
    if set(read)!={o.wires[0] for o in preps}:raise ValueError("ancilla lifecycle")
    chosen,ledger=choose_flags(base,count)
    def row(tick):
        raw=[]
        for o in tick:
            if o.kind=='cnot':raw.append({'kind':'CX','wires':list(o.wires)})
            elif o.kind=='prep':raw.append({'kind':'PREP_'+o.basis,'wires':list(o.wires)})
            elif o.kind=='readout':raw.append({'kind':'MEAS_'+o.basis,'wires':list(o.wires),'outcome':o.obs})
        return raw
    raw=[row(t) for t in base.ticks];bracket=[];flags={}
    for i,q in enumerate(chosen):
        anc=base.max_wire+i;axis=read[q].basis;fb='X' if axis=='Z' else 'Z';slot=base.obs_limit+i
        raw[0].append({'kind':'PREP_'+fb,'wires':[anc]})
        raw[-1].append({'kind':'MEAS_'+fb,'wires':[anc],'outcome':slot})
        bracket.append({'kind':'CX','wires':[anc,q] if axis=='Z' else [q,anc]})
        flags[str(read[q].obs)]=slot
    if count:raw=[raw[0],bracket,*raw[1:-1],bracket,raw[-1]]
    s=PhysicalFlagSchedule(c,raw,max_wire=base.max_wire+count,obs_limit=base.obs_limit+count,correlated=True)
    primary=[None]*base.obs_limit
    for i,o in enumerate(base._ops):
        if o.kind!='readout':continue
        q=1<<o.wires[0];primary[o.obs]=base._pullback(q if o.basis=='X' else 0,q if o.basis=='Z' else 0,i)
    cert=s.ideal_certificate(tuple(primary)+((0,0),)*count)
    for q in range(c.n):
        for x,z in [(1<<q,0),(0,1<<q)]:
            v=s.execute(x,z);assert(v.history,v.x,v.z)==(response(quotient(c,x,z)),x,z)
    return s,response,{'flags':flags,'selection':ledger,'ideal':cert}


def shared_flag_parallel_base(base,response,group_size):
    """Measure parity of dangerous ancilla faults in small same-axis groups.

    One flag per group, two actual couplings per selected main check.
    A single ordinary hook flips its group's observed flag. Multi-hook
    parity cancellation remains possible and must be modeled.
    """
    if not 2<=group_size<=8:raise ValueError("group size")
    c=base.code
    preps=[o for o in base.ticks[0] if o.kind=='prep'];reads=[o for o in base.ticks[-1] if o.kind=='readout']
    if len(preps)!=len(reads) or len(preps)!=sum(o.kind=='prep' for o in base._ops):raise ValueError("one simultaneous bank required")
    read={o.wires[0]:o for o in reads}
    if set(read)!={o.wires[0] for o in preps}:raise ValueError("ancilla lifecycle")
    def op_row(tick):
        raw=[]
        for o in tick:
            if o.kind=='cnot':raw.append({'kind':'CX','wires':list(o.wires)})
            elif o.kind=='prep':raw.append({'kind':'PREP_'+o.basis,'wires':list(o.wires)})
            elif o.kind=='readout':raw.append({'kind':'MEAS_'+o.basis,'wires':list(o.wires),'outcome':o.obs})
        return raw
    raw=[op_row(t) for t in base.ticks];bracket=[[] for _ in range(group_size)];groups=[]
    for axis in ('Z','X'):
        ids=sorted((q for q in read if read[q].basis==axis),key=lambda q:read[q].obs)
        # Separate high-overlap stabilizers when possible: distribute sorted
        # check slots across groups by a fixed strided assignment.
        ng=(len(ids)+group_size-1)//group_size
        for g in range(ng):
            block=ids[g::ng];anc=base.max_wire+len(groups);fb='X' if axis=='Z' else 'Z';slot=base.obs_limit+len(groups)
            groups.append({'checks':[read[q].obs for q in block],'flag_slot':slot,'basis':axis})
            raw[0].append({'kind':'PREP_'+fb,'wires':[anc]})
            raw[-1].append({'kind':'MEAS_'+fb,'wires':[anc],'outcome':slot})
            for i,q in enumerate(block):bracket[i].append({'kind':'CX','wires':[anc,q] if axis=='Z' else [q,anc]})
    bracket=[v for v in bracket if v]
    raw=[raw[0],*bracket,*raw[1:-1],*reversed(bracket),raw[-1]]
    s=PhysicalFlagSchedule(c,raw,max_wire=base.max_wire+len(groups),obs_limit=base.obs_limit+len(groups),correlated=True)
    primary=[None]*base.obs_limit
    for i,o in enumerate(base._ops):
        if o.kind!='readout':continue
        q=1<<o.wires[0];primary[o.obs]=base._pullback(q if o.basis=='X' else 0,q if o.basis=='Z' else 0,i)
    cert=s.ideal_certificate(tuple(primary)+((0,0),)*len(groups))
    for q in range(c.n):
        for x,z in [(1<<q,0),(0,1<<q)]:
            v=s.execute(x,z);assert(v.history,v.x,v.z)==(response(quotient(c,x,z)),x,z)
    return s,response,{'groups':groups,'ideal':cert}
