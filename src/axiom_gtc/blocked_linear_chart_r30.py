"""Certified block elimination of relative binary charts.

Deduplicate nonzero block signatures to cancel several coordinates with one
row XOR. Forward/backward triangular invariants permit exact in-place
synthesis with no clean wires. Try primal and transposed representations;
retain the previous scalar Gaussian route. No minimum-count claim.
"""
from .affine_phase_network import _coord_solver,_terminal_best


def _mat_transpose(rows):
    n=len(rows);return tuple(sum(1<<j for j,r in enumerate(rows) if r>>i&1) for i in range(n))


def _eliminate(matrix,block,*,balanced=False,parallel_stars=False):
    a=list(matrix);n=len(a);g=[]
    def toggle(c,t):a[t]^=a[c];g.append((c,t))
    def dedup(indices,mask):
        groups={}
        for i in indices:
            v=a[i]&mask
            if v:groups.setdefault(v,[]).append(i)
        for group in groups.values():
            if not balanced:
                for i in group[1:]:toggle(group[0],i)
            else:
                active=group
                while len(active)>1:
                    next_layer=[]
                    for j in range(0,len(active)-1,2):
                        c,t=active[j:j+2];toggle(c,t);next_layer.append(c)
                    if len(active)%2:next_layer.append(active[-1])
                    active=next_layer
    def star(c,targets):
        targets=tuple(targets)
        if parallel_stars:
            from .parallel_affine_stars import _fanout
            for _,u,v in _fanout(c,targets):toggle(u,v)
        else:
            for t in targets:toggle(c,t)
    # Forward block signatures; previously cleared columns are invariant.
    for start in range(0,n,block):
        end=min(start+block,n);mask=((1<<end)-1)^((1<<start)-1);dedup(range(start,n),mask)
        for i in range(start,end):
            if not a[i]>>i&1:
                j=next((j for j in range(i+1,n) if a[j]>>i&1),None)
                if j is None:raise ArithmeticError('singular chart')
                toggle(j,i)
            star(i,[j for j in range(i+1,n) if a[j]>>i&1])
    if any((v&((1<<i)-1)) or not v>>i&1 for i,v in enumerate(a)):raise ArithmeticError('forward triangular invariant')
    # Backward deduplication: donor index larger than recipient, so ones on
    # the diagonal and all earlier zeros survive. Then eliminate above.
    for end in range(n,0,-block):
        start=max(0,end-block);mask=((1<<end)-1)^((1<<start)-1);dedup(range(start-1,-1,-1),mask)
        for i in range(end-1,start-1,-1):
            star(i,[j for j in range(i) if a[j]>>i&1])
    if a!=[1<<i for i in range(n)]:raise ArithmeticError('block elimination invariant')
    return tuple(reversed(g))


def _depth(path,n):
    ready=[0]*n
    for a,b in path:ready[a]=ready[b]=max(ready[a],ready[b])+1
    return max(ready,default=0)


def linear_chart_candidates(rows,target,*,blocks=(2,3,4,5,6,8)):
    rows=tuple(rows);target=tuple(target);n=len(rows)
    if not 1<=n<=256 or len(target)!=n or any(type(v) is not int or not 0<v<1<<n for v in rows+target):raise ValueError('chart shape')
    if any(type(k) is not int or not 1<=k<=16 for k in blocks):raise ValueError('block bounds')
    solve=_coord_solver(rows);relative=tuple(solve(v) for v in target);_coord_solver(relative)
    out={'scalar':_terminal_best(rows,target)}
    if rows!=target and n>=8:
        transposed=_mat_transpose(relative)
        for w in dict.fromkeys(blocks):
            out[f'block_{w}']=_eliminate(relative,w)
            # Product transposition reverses gate order and exchanges CNOT roles.
            out[f'transposed_{w}']=tuple((b,a) for a,b in reversed(_eliminate(transposed,w)))
            for variant,par in (('balanced',False),('parallel',True)):
                out[f'block_{w}_{variant}']=_eliminate(relative,w,balanced=True,parallel_stars=par)
                out[f'transposed_{w}_{variant}']=tuple((b,a) for a,b in reversed(_eliminate(transposed,w,balanced=True,parallel_stars=par)))
    for k,path in out.items():
        v=list(rows)
        for a,b in path:v[b]^=v[a]
        if tuple(v)!=target:raise ArithmeticError('relative chart replay '+k)
    return out


def blocked_linear_chart(rows,target,*,mode='cx'):
    n=len(rows);candidates=linear_chart_candidates(rows,target)
    if mode=='cx':key=lambda p:(len(p),_depth(p,n))
    elif mode=='depth':key=lambda p:(_depth(p,n),len(p))
    else:raise ValueError('mode')
    name,path=min(candidates.items(),key=lambda z:key(z[1]))
    return {'path':path,'route':name,'cx':len(path),'depth':_depth(path,n),'scalar_cx':len(candidates['scalar']),'scalar_depth':_depth(candidates['scalar'],n)}
