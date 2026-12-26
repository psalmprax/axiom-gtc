"""Lower affine conjectures to reversible CNOT/X/Z/NEG circuits."""

def _rows(rows):
    rows=tuple(rows);n=len(rows)
    if not 1<=n<=4 or any(type(r) is not int or not 0<r<1<<n for r in rows):raise ValueError('invalid linear matrix')
    return rows

def gaussian(rows):
    """Deterministic exact baseline; SWAP decomposed into three CNOTs."""
    rows=_rows(rows);n=len(rows);state=list(rows);undo=[]
    def add(a,b):state[b]^=state[a];undo.append((a,b))
    for i in range(n):
        if not (state[i]>>i&1):
            j=next((k for k in range(i+1,n) if state[k]>>i&1),None)
            if j is None:raise ValueError('singular affine matrix')
            add(i,j);add(j,i);add(i,j)
        for j in range(n):
            if j!=i and state[j]>>i&1:add(i,j)
    if state!=[1<<i for i in range(n)]:raise ValueError('singular affine matrix')
    return tuple(reversed(undo))

def compile_affine(claim,path,wires):
    rows=_rows(claim['rows']);n=len(rows);wires=tuple(wires);path=tuple(tuple(x) for x in path)
    if len(wires)!=n or len(set(wires))!=n or any(type(w) is not int or w<0 for w in wires):raise ValueError('wire contract')
    b=claim['offset'];p=claim['phase_mask'];c=claim['phase_constant']
    if any(type(x) is not int or not 0<=x<1<<n for x in (b,p)) or type(c) is not int or c not in (0,1):raise ValueError('invalid affine claim')
    state=[1<<i for i in range(n)];out=[('NEG',)] if c else []
    out.extend(('Z',wires[i]) for i in range(n) if p>>i&1)
    for a,d in path:
        if type(a) is not int or type(d) is not int or a==d or not (0<=a<n and 0<=d<n):raise ValueError('invalid path')
        state[d]^=state[a];out.append(('CX',wires[a],wires[d]))
    if tuple(state)!=rows:raise ValueError('wrong synthesis path')
    out.extend(('X',wires[i]) for i in range(n) if b>>i&1)
    return tuple(out)
