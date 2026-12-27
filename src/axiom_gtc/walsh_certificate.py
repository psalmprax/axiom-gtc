"""Independent exact checker for the signed orbit / elimination certificate.

Does not import the executor, its basis solver, phase routines or scheduler.
Uses integer Pauli multiplication and direct primal graph scope replay.
"""
from collections import defaultdict


def verify_walsh_certificate(n,terms,initial,cert):
    try:
        if type(n)!=int or not 1<=n<=256 or type(initial)!=int or not 0<=initial<1<<n:return False
        if cert['qubits']!=n or cert['initial']!=initial:return False
        actual=defaultdict(int)
        for w,x,z in terms:
            if any(type(a)!=int for a in (w,x,z)) or not(0<=x<1<<n and 0<=z<1<<n):return False
            actual[x,z]+=w
        actual={p:w for p,w in actual.items() if w}
        pp=list(actual)
        if any(((a&d).bit_count()+(b&c).bit_count())&1 for i,(a,b) in enumerate(pp) for c,d in pp[i+1:]):return False
        basis=[tuple(v) for v in cert['basis']];r=len(basis);piv={}
        if any(p not in actual for p in basis):return False
        for x,_ in basis:
            while x:
                k=x.bit_length()-1
                if k not in piv:piv[k]=x;break
                x^=piv[k]
            if not x:return False
        if cert['global_x_rank']!=r or cert['support_upper_bound']!=1<<r:return False
        m=sum(bool(x) for x,z in actual);null=m-r
        if cert['nonzero_x_terms']!=m or cert['nullity']!=null or cert['coherent_paths_per_reachable_target']!=1<<null:return False
        consumed={};merged=defaultdict(int)
        for w,x,z,c,sign in cert['signed_coordinate_terms']:
            if any(type(a)!=int for a in (w,x,z,c,sign)) or (x,z) in consumed or actual.get((x,z))!=w or not (0<=c<1<<r) or sign not in (-1,1):return False
            X=Z=phase=0;scope=[]
            for i,(a,b) in enumerate(basis):
                if c>>i&1:
                    scope.append(i);phase+=(a&b).bit_count()+2*(Z&a).bit_count();X^=a;Z^=b
            if X!=x:return False
            delta=((x&z).bit_count()+2*(z&initial).bit_count()-phase-2*(Z&initial).bit_count())%4
            if delta!=(0 if sign==1 else 2):return False
            consumed[x,z]=w;merged[tuple(scope)]+=sign*w
        if consumed!=actual:return False
        proposed={};scopes=[]
        for s,w in cert['effective_factors']:
            s=tuple(s)
            if s in proposed or tuple(sorted(set(s)))!=s or any(type(i)!=int or not 0<=i<r for i in s) or type(w)!=int or not w:return False
            proposed[s]=w;scopes.append(s)
        if proposed!={s:w for s,w in merged.items() if w}:return False
        order=cert['elimination_order']
        if sorted(order)!=list(range(r)):return False
        active=[set(s) for s in scopes];width=0;work=sum(2**len(s) for s in active)
        for v in order:
            touched=[s for s in active if v in s];untouched=[s for s in active if v not in s];union={v}
            for s in touched:union|=s
            width=max(width,len(union));work+=2**len(union)*max(1,len(touched));active=untouched+[union-{v}]
        return not any(active) and width==cert['max_live_variables'] and work==cert['contraction_work_per_query']
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError):return False
