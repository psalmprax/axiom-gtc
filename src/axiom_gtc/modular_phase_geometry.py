"""Exact phase-polynomial congruences, beyond literal parity dictionaries.

For angles in pi/4 units, the Boolean multilinear expansion of parity is
sum_{nonempty S subset mask} (-2)^(|S|-1) prod_{i in S} x_i. Modulo 8,
terms of degree >=4 vanish. The resulting coefficients are an exact compact
certificate for projective equivalence for arbitrary input, not a sampled
truth table. General dyadic/nonrational-pi coefficients are retained exactly.
"""
from itertools import combinations
from fractions import Fraction
from .affine_phase_network import phase_signature,AffinePhase,_bits,_eligible,synthesize_affine_phase,_emit_path,_greedy_path
from .continuous_heisenberg import PhaseAngle as A,compile_continuous
from .reconciled_full_unitary import _proxy


def _split(angle):
    # Only rational-pi multiples of pi/4 are moved through identities.
    k=int(4*angle.p)
    return k%8,A(angle.r,angle.p-Fraction(k,4))


def phase_congruence(signature):
    """Independent exact canonical certificate over dyadic pi/4 coefficients."""
    poly={};residual={}
    for mask,a in signature.phases:
        k,rest=_split(a)
        if rest!=A():residual[mask]=rest
        if not k:continue
        bits=tuple(_bits(mask))
        for degree in (1,2,3):
            c=(k*((-2)**(degree-1)))%8
            if not c:continue
            for s in combinations(bits,degree):
                m=sum(1<<i for i in s);v=(poly.get(m,0)+c)%8
                if v:poly[m]=v
                else:poly.pop(m,None)
    return signature.rows,signature.shift,tuple(sorted(poly.items())),tuple(sorted(residual.items()))


def _span(basis):
    rows=[0]
    for b in basis:
        if b in rows:return None
        rows+= [x^b for x in rows]
    return tuple(sorted(rows[1:]))


def _cost(d,objective):
    # T count corresponds to odd parity exponents; Clifford phases free only
    # in this abstract fault-tolerant T metric, not in physical hardware.
    t=sum(v&1 for v in d.values());cx=sum(2*(m.bit_count()-1) for m in d);rot=len(d)
    if objective=='t':return t,cx,rot
    if objective=='cx':return cx,t,rot
    return rot,cx,t


def _moves(d,n,cap):
    """Bounded identity dictionary. Include coordinate bases plus learned
    low-weight parity bases; a d-dimensional span's nonzero parity sum is
    always either 0 or 2^(d-1). Multiplying by 8/2^(d-1) is zero mod 8.
    """
    # Sparse small bases are a deterministic proposal, not a universal RM decoder.
    support=sorted({b for m in d for b in _bits(m)})
    unit=tuple(1<<b for b in support);basis=tuple(sorted(set(d)|set(unit),key=lambda m:(m.bit_count(),m)))
    seen=set();moves=[];attempts=0
    for dim in (2,3,4):
        # Up to two hundred thousand attempted tuples, globally bounded.
        for pool in (unit,basis[:min(24,len(basis))]):
            for b in combinations(pool,dim):
                attempts+=1
                if attempts>cap:return tuple(moves),attempts-1
                s=_span(b)
                if s is None or s in seen:continue
                seen.add(s);delta=8//(1<<(dim-1))
                # A useful identity must intersect current support; later
                # iterations regenerate the proposals around new parities.
                if sum(m in d for m in s)*2<len(s):continue
                moves.append((s,delta))
    return tuple(moves),attempts


def optimize_coefficients(signature,n,*,objective='cx',rounds=6,move_cap=50000):
    if objective not in ('t','cx','rotation') or type(rounds) is not int or not 1<=rounds<=20 or type(move_cap) is not int or not 1<=move_cap<=250000:raise ValueError('bounds')
    d={};residual={}
    for m,a in signature.phases:
        k,r=_split(a)
        if k:d[m]=k
        if r!=A():residual[m]=r
    original=dict(d);moves_used=[];attempts=0
    for _ in range(rounds):
        moves,steps=_moves(d,n,max(0,move_cap-attempts));attempts+=steps
        best=None;old=_cost(d,objective)
        for masks,delta in moves:
            for sign in (-1,1):
                q=dict(d)
                for m in masks:
                    v=(q.get(m,0)+sign*delta)%8
                    if v:q[m]=v
                    else:q.pop(m,None)
                cost=_cost(q,objective)
                if cost<old and (best is None or cost<best[0]):best=(cost,q,masks,sign*delta)
        if best is None:break
        _,d,masks,delta=best;moves_used.append({'masks':masks,'delta':delta})
        if attempts>=move_cap:break
    phases={**residual}
    for m,k in d.items():phases[m]=phases.get(m,A())+A.pi(k,4)
    phases={m:a for m,a in phases.items() if a!=A()}
    candidate=AffinePhase(signature.rows,signature.shift,tuple(sorted(phases.items())))
    if phase_congruence(candidate)!=phase_congruence(signature):raise ArithmeticError('modular phase certificate')
    return {'signature':candidate,'moves':tuple(moves_used),'attempts':attempts,'old_cost':_cost(original,objective),'new_cost':_cost(d,objective)}


def exact_minimum_t(signature,*,state_cap=1<<18):
    """Exhaustive syndrome-coset minimum odd-coefficient count for <=6 active
    input bits. Every T parity vector with the same degree<=3 binary syndrome
    is liftable to a modulo-8 equivalent polynomial: quadratic differences
    are repaired by even pair coefficients, then linear differences by even
    singleton coefficients. The returned bound is restricted to this phase
    grammar and active register; it is not an unrestricted Clifford+T bound.
    """
    if type(state_cap) is not int or not 1<=state_cap<=1<<22:raise ValueError('state cap')
    active=sorted({i for m,_ in signature.phases for i in _bits(m)})
    if not active or len(active)>6 or any(_split(a)[1]!=A() for _,a in signature.phases):return None
    n=len(active);pack=lambda m:sum(1<<j for j,i in enumerate(active) if m>>i&1)
    unpack=lambda m:sum(1<<active[i] for i in _bits(m))
    d={pack(m):_split(a)[0] for m,a in signature.phases if _split(a)[0]}
    constraints=[sum(1<<j for j in c) for degree in (1,2,3) for c in combinations(range(n),degree)]
    piv={};kernel=[];columns=[]
    for mask in range(1,1<<n):
        syndrome=sum(1<<i for i,c in enumerate(constraints) if mask&c==c);columns.append(syndrome)
        comb=1<<(mask-1);v=syndrome
        while v:
            k=v.bit_length()-1
            if k not in piv:piv[k]=(v,comb);break
            p,q=piv[k];v^=p;comb^=q
        else:kernel.append(comb)
    if 1<<len(kernel)>state_cap:return None
    origin=sum(1<<(m-1) for m,k in d.items() if k&1)
    # Gray traversal visits every coset member exactly once.
    cur=best=origin;minimum=origin.bit_count()
    weight_masks=[sum(1<<(m-1) for m in range(1,1<<n) if m.bit_count()==k) for k in range(1,n+1)]
    support_cost=lambda v:sum(i*(v&mask).bit_count() for i,mask in enumerate(weight_masks))
    best_weight=support_cost(best)
    for i in range(1,1<<len(kernel)):
        cur^=kernel[(i&-i).bit_length()-1];c=cur.bit_count()
        if c<=minimum:
            w=support_cost(cur)
            if c<minimum or (w,cur)<(best_weight,best):best=cur;minimum=c;best_weight=w
    def syndrome(v):
        result=0
        for i in _bits(v):result^=columns[i]
        return result
    if syndrome(best)!=syndrome(origin):raise ArithmeticError('coset syndrome')
    # Lift the minimal odd support using original retained odd coefficients
    # where possible. Even adjustments never change the T count.
    coeff={j+1:d.get(j+1,1) if d.get(j+1,1)&1 else 1 for j in _bits(best)}
    def poly(c):
        out={}
        for m,k in c.items():
            for degree in (1,2,3):
                for s in combinations(tuple(_bits(m)),degree):
                    b=sum(1<<i for i in s);out[b]=(out.get(b,0)+k*(-2)**(degree-1))%8
        return out
    target=poly(d);current=poly(coeff)
    for m in constraints:
        if m.bit_count()==3 and (target.get(m,0)-current.get(m,0))%8:raise ArithmeticError('cubic mismatch')
    for m in constraints:
        if m.bit_count()!=2:continue
        diff=(target.get(m,0)-current.get(m,0))%8
        if diff not in (0,4):raise ArithmeticError('quadratic lift parity')
        if diff:coeff[m]=(coeff.get(m,0)+2)%8
    current=poly(coeff)
    for m in constraints:
        if m.bit_count()!=1:continue
        diff=(target.get(m,0)-current.get(m,0))%8
        if diff&1:raise ArithmeticError('linear lift parity')
        if diff:coeff[m]=(coeff.get(m,0)+diff)%8
    candidate=AffinePhase(signature.rows,signature.shift,tuple(sorted((unpack(m),A.pi(k,4)) for m,k in coeff.items() if k)))
    if phase_congruence(candidate)!=phase_congruence(signature):raise ArithmeticError('exact odd-coset certificate')
    if sum(_split(a)[0]&1 for _,a in candidate.phases)!=minimum:raise ArithmeticError('wrong odd count')
    return {'signature':candidate,'optimal_t':minimum,'original_t':origin.bit_count(),'kernel_dimension':len(kernel),'enumerated':1<<len(kernel),'active_bits':n}

def modular_phase_options(n,program,*,rounds=6,move_cap=50000,exact_t_state_cap=1<<18):
    sig=phase_signature(n,program);original=phase_congruence(sig);out={}
    # Certificates scale polynomially with support width for pi/4 angles;
    # bounded optimization avoids combinatorial exploration on dense blocks.
    if len(sig.phases)>256 or n>64:return out
    exact=exact_minimum_t(sig,state_cap=exact_t_state_cap)
    if exact is not None and exact['optimal_t']<exact['original_t']:
        for mode in ('near','target','coverage'):
            p=_emit_path(exact['signature'],_greedy_path(exact['signature'],mode))
            if phase_congruence(phase_signature(n,p))!=original:raise ArithmeticError('minimum T emission')
            out['exact_t_'+mode]={'program':p,'certificate':{k:v for k,v in exact.items() if k!='signature'}}
    for obj in ('cx','t','rotation'):
        r=optimize_coefficients(sig,n,objective=obj,rounds=rounds,move_cap=move_cap)
        if not r['moves']:continue
        for mode in ('near','target','coverage'):
            p=_emit_path(r['signature'],_greedy_path(r['signature'],mode))
            if phase_congruence(phase_signature(n,p))!=original:raise ArithmeticError('emitted modular certificate')
            out[f'{obj}_{mode}']={'program':p,'certificate':{k:v for k,v in r.items() if k!='signature'}}
    return out


def modular_phase_candidates(n,program,*,block_cap=256,move_cap=50000):
    program=tuple(program);compile_continuous(n,program,fold=False)
    if type(block_cap) is not int or not 1<=block_cap<=4096:raise ValueError('block cap')
    out={m:[] for m in ('cx','depth','t')};records=[];i=0
    while i<len(program):
        if not _eligible(program[i]):
            for rows in out.values():rows.append(program[i])
            i+=1;continue
        j=i+1
        while j<len(program) and j-i<block_cap and _eligible(program[j]):j+=1
        block=program[i:j];options=modular_phase_options(n,block,move_cap=move_cap)
        for m,rows in out.items():
            def key(item):
                p=item[1]['program']
                if m=='t':return (sum(_split(a[3] if isinstance(a[3],A) else A.radians(a[3]))[0]&1 for a in p if a[0]=='R'),_proxy(p,'cx'))
                return _proxy(p,m)
            # Original route always retained by the local selector.
            k,p=min({'original':{'program':block},**options}.items(),key=key);rows.extend(p['program'])
            if k!='original':records.append({'start':i,'stop':j,'mode':m,'route':k,**p['certificate']})
        i=j
    return {f'modular_{m}':{'program':tuple(rows),'records':tuple(records)} for m,rows in out.items()}


def factorized_exact_t(n,program,*,state_cap=1<<18):
    """Wide tensor factors of phase support with exact per-factor odd minima.

    Cross-factor borrowing is not searched: the sum of factor minima is an
    optimum only for the factor-preserving phase grammar. The final affine
    map can couple factors and is restored separately, exactly.
    """
    from .affine_phase_network import _terminal_best
    if type(n) is not int or not 1<=n<=256:raise ValueError('width')
    sig=phase_signature(n,program);links={}
    for mask,a in sig.phases:
        support=set(_bits(mask))
        for i in support:links.setdefault(i,set()).update(support)
    groups=[];unseen=set(links)
    while unseen:
        comp={min(unseen)};queue=list(comp)
        while queue:
            more=links[queue.pop()]-comp;comp.update(more);queue.extend(more)
        unseen-=comp;groups.append(sorted(comp))
    phases=[];records=[];out=[]
    for group in groups:
        mask=sum(1<<i for i in group);p=tuple((m,a) for m,a in sig.phases if m&mask)
        part=AffinePhase(tuple(1<<i for i in range(n)),0,p);r=exact_minimum_t(part,state_cap=state_cap)
        chosen=r['signature'] if r else part;phases.extend(chosen.phases)
        if r:records.append({'wires':tuple(group),**{k:v for k,v in r.items() if k!='signature'}})
        else:records.append({'wires':tuple(group),'refused':'factor exceeds exact domain or cap'})
        # Compact factor for phase network, then independently lift its rows.
        def pack(m):return sum(1<<j for j,i in enumerate(group) if m>>i&1)
        def unpack(m):return sum(1<<group[i] for i in _bits(m))
        small=AffinePhase(tuple(1<<i for i in range(len(group))),0,tuple((pack(m),a) for m,a in chosen.phases))
        best=min((_emit_path(small,_greedy_path(small,mode)) for mode in ('near','target','coverage')),key=lambda v:_proxy(v,'cx'))
        for op,*w in best:
            if op=='R':out.append(('R',0,unpack(w[1]),w[2]))
            else:out.append((op,*(group[i] for i in w)))
    out.extend(('CX',c,t) for c,t in _terminal_best(tuple(1<<i for i in range(n)),sig.rows));out.extend(('X',i) for i in _bits(sig.shift));out=tuple(out)
    if phase_congruence(phase_signature(n,out))!=phase_congruence(sig):raise ArithmeticError('factorized phase congruence')
    complete=all('optimal_t' in r for r in records)
    return {'program':out,'factors':tuple(records),'original_t':sum(_split(a)[0]&1 for _,a in sig.phases if _split(a)[1]==A()),'factor_minimum_t':sum(r['optimal_t'] for r in records) if complete else None,'all_factors_exact':complete}
