"""Experimental affine and parity-network synthesis, local ZX-style rewrites."""
from .omega_qdc_unitary import phase,simplify,invert


def decode(n,g):
    # Independent proposal representation: masks use bits 0..n-1;
    # constants are separate affine flags, unlike APEDP's verifier.
    rows=[1<<i for i in range(n)];offset=[0]*n;phases={};global_phase=0
    def add(mask,k,c=0):
        nonlocal global_phase
        if c:global_phase+=k;k=-k
        if mask:phases[mask]=(phases.get(mask,0)+k)%8
    for op,*q in g:
        if op.startswith('G'):global_phase+=int(op[1]);continue
        a=q[0]
        if op=='CX':b=q[1];rows[b]^=rows[a];offset[b]^=offset[a]
        elif op=='SWAP':b=q[1];rows[a],rows[b]=rows[b],rows[a];offset[a],offset[b]=offset[b],offset[a]
        elif op=='X':offset[a]^=1
        elif op=='Y':add(rows[a],4,offset[a]);offset[a]^=1;global_phase+=2
        elif op=='CZ':b=q[1];add(rows[a],2,offset[a]);add(rows[b],2,offset[b]);add(rows[a]^rows[b],-2,offset[a]^offset[b])
        elif op in ('T','TDG','S','SDG','Z'):add(rows[a],{'T':1,'TDG':7,'S':2,'SDG':6,'Z':4}[op],offset[a])
        else:raise ValueError('unsupported monomial proposal')
    return rows,offset,{m:k for m,k in phases.items() if k},global_phase%8

def solve(rows):
    piv={}
    for i,r in enumerate(rows):
        mask=1<<i
        while r:
            h=r.bit_length()-1
            if h in piv:p,m=piv[h];r^=p;mask^=m
            else:piv[h]=(r,mask);break
        if not r:raise ValueError('singular row frame')
    def encode(v):
        s=0
        while v:
            h=v.bit_length()-1
            if h not in piv:raise ValueError('row frame span')
            p,r=piv[h];v^=p;s^=r
        return s
    return encode

def eliminate(rows,policy='first'):
    """Row operation circuit reduces rows to identity. Three-CX row swaps."""
    rows=list(rows);n=len(rows);out=[]
    def cx(a,b):rows[b]^=rows[a];out.append(('CX',a,b))
    order=range(n) if policy!='reverse' else range(n-1,-1,-1)
    settled=set()
    for i in order:
        if not (rows[i]>>i&1):
            js=[j for j in range(n) if j not in settled and rows[j]>>i&1]
            if not js:raise ValueError('singular matrix')
            j=min(js,key=lambda j:(rows[j].bit_count(),j)) if policy=='sparse' else js[0]
            # Pivot via row addition, not a three-CX swap. Existing pivot columns remain zero.
            cx(j,i)
        for j in range(n):
            if j!=i and rows[j]>>i&1:cx(i,j)
        settled.add(i)
    if rows!=[1<<i for i in range(n)]:raise ValueError('linear elimination')
    return tuple(out)

def lower(n,rows,offset,terms,global_phase,*,policy='greedy',elimination='first'):
    """Synthesize phase-parity terms in a retained linear frame then match target.
    Every phase operates on a row equal to the intended parity. Final transform
    is relative to the retained frame, not separately uncomputed per gadget.
    """
    frame=[1<<i for i in range(n)];out=[];pending=dict(terms)
    while pending:
        enc=solve(frame)
        if policy=='greedy':m=min(pending,key=lambda r:(enc(r).bit_count(),r.bit_count(),r))
        elif policy=='reverse':m=max(pending)
        else:m=min(pending)
        k=pending.pop(m);v=enc(m);qs=[j for j in range(n) if v>>j&1]
        if not qs:raise ValueError('empty parity')
        # Prefer row with higher reuse potential among upcoming parity terms.
        t=qs[-1] if policy=='reverse' else qs[0]
        for j in qs:
            if j!=t:out.append(('CX',j,t));frame[t]^=frame[j]
        if frame[t]!=m:raise ArithmeticError('parity frame')
        out.extend(phase(k,t))
        if len(out)>50000:raise ValueError('gate budget')
    enc=solve(frame);relative=[enc(v) for v in rows];out+=invert(eliminate(relative,elimination))
    out.extend(('X',i) for i,b in enumerate(offset) if b)
    if global_phase%8:out.append(('G'+str(global_phase%8),))
    return tuple(out)

def direct(n,rows,offset,terms,global_phase=0,elimination='first'):
    out=[]
    for m,k in sorted(terms.items()):
        q=[i for i in range(n) if m>>i&1];t=q[-1];g=[('CX',i,t) for i in q[:-1]];out+=g+list(phase(k,t))+g[::-1]
    out+=invert(eliminate(rows,elimination));out += [('X',i) for i,b in enumerate(offset) if b]
    if global_phase%8:out.append(('G'+str(global_phase%8),))
    return tuple(out)

def zx_local(g):
    """Restricted exact ZX color-change / spider fusion patterns. Not a general
    ZX diagram normalizer; external full ZX engine is compared separately.
    """
    g=list(simplify(g));out=[];i=0
    while i<len(g):
        z=g[i:i+5]
        if len(z)==5 and z[0][0]==z[1][0]==z[3][0]==z[4][0]=='H' and z[2][0]=='CX' and set(x[1] for x in z[:2])==set(z[2][1:])==set(x[1] for x in z[3:]):
            out.append(('CX',z[2][2],z[2][1]));i+=5;continue
        if len(z)>=3 and z[0][0]==z[2][0]=='H' and z[1][0]=='CX' and z[0][1]==z[2][1]==z[1][2]:
            out.append(('CZ',z[1][1],z[1][2]));i+=3;continue
        out.append(g[i]);i+=1
    return tuple(simplify(out))

def graph_encoder(n,edges,word):
    p=(word&-word).bit_length()-1
    g=[('CX',p,i) for i in range(n) if i!=p and word>>i&1]+[('H',i) for i in range(n)]+[('CZ',a,b) for a,b in edges]
    return tuple(g),p

def virtual_measurement(data,width,source):
    """Virtualize clean target-only computations before X-basis measurement.
    RANDOM is an explicit classical randomness capability, not a KMB opcode.
    The independent instrument checker validates all branch phases.
    """
    out=[];i=0
    while i<len(source):
        g=tuple(source[i]);op,*q=g
        if op in ('X','CX','CCX') and q[-1]>=data and all(j<data for j in q[:-1]):
            t=q[-1];j=i;pending=[]
            # Require no earlier or subsequent reference to this clean scratch.
            if any(t in item[1:] for item in source[:i]):out.append(g);i+=1;continue
            while j<len(source):
                o,*a=source[j]
                if o not in ('X','CX','CCX') or a[-1]!=t or not all(k<data for k in a[:-1]):break
                pending.append((o,a[:-1]));j+=1
            if j<len(source) and tuple(source[j][:2])==('HMR',t) and not any(t in x[1:] for x in source[j+1:]):
                b=source[j][2];out.append(('RANDOM',b))
                # Global branch phase from X on the scratch needs explicit
                # conditional global sign; this limited proposal rejects it.
                if any(o=='X' for o,a in pending):out.pop();out.append(g);i+=1;continue
                for o,a in pending:out.append(('IF',b,'Z' if o=='CX' else 'CZ',*a))
                i=j+1;continue
        out.append(g);i+=1
    # Adjacent identical conditional phase gates cancel.
    stack=[]
    for g in out:
        if stack and g==stack[-1] and g[0]=='IF' and g[2] in ('Z','CZ','CCZ'):stack.pop()
        else:stack.append(g)
    used=[]
    for op,*q in stack:
        if op=='IF':used+=q[2:]
        elif op=='HMR':used+=q[:1]
        elif op!='RANDOM':used+=q
    return max(data,max(used,default=-1)+1),tuple(stack)

def gadget_windows(n,g,reduce_terms):
    """Recognize compute / single parity phase / uncompute gadgets and
    rewrite only contiguous gadget runs; keep surrounding linear frames intact.
    reduce_terms is a proposer, never the verifier. Useful for locality-aware
    portfolios rather than globally retaining a potentially dense frame.
    """
    powers={'T':1,'TDG':7,'S':2,'SDG':6,'Z':4};g=tuple(map(tuple,g));out=[];i=0
    def parse(i):
        start=i;walk=[];t=None;mask=0
        while i<len(g) and g[i][0]=='CX' and len(walk)<n:
            _,a,b=g[i]
            if t is not None and b!=t:break
            t=b;mask^=1<<a;walk.append(g[i]);i+=1
        if i>=len(g) or g[i][0] not in powers or (t is not None and g[i][1]!=t):return None
        op,q=g[i];end=i+1+len(walk)
        if g[i+1:end]!=tuple(reversed(walk)):return None
        return end,mask^(1<<q),powers[op]
    while i<len(g):
        x=parse(i)
        if x is None:out.append(g[i]);i+=1;continue
        start=i;terms={}
        while x is not None:
            i,m,k=x;terms[m]=(terms.get(m,0)+k)%8;x=parse(i) if i<len(g) else None
        terms={m:k for m,k in terms.items() if k};new=reduce_terms(terms)
        out+=direct(n,[1<<j for j in range(n)],[0]*n,new)
    return tuple(out)
