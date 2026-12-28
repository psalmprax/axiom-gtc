"""Exact commutation DAG reordering of bounded full-unitary windows.

Only reorder gates across pairwise projectively commuting operations. A
noncommuting or unproved pair imposes an immutable ordering edge. Exact
Pauli conjugation or local signed-Clifford tableaux certify overlaps.
"""
from functools import lru_cache
from .affine_phase_network import _eligible,_bits,affine_phase_candidates
from .continuous_heisenberg import compile_continuous
from .clifford_reconciliation import signed_tableau,CLIFFORD
from .exact_frame_simulator import Pauli
from .exact_symmetry_gate_filter import conjugate_forward
from .parallel_affine_stars import parallel_stars
from .pauli_subspace_compiler import resource_proxy


def _support(row):
    return row[1]|row[2] if row[0]=='R' else sum(1<<i for i in row[1:])

@lru_cache(maxsize=131072)
def _commutes(a,b):
    if not (_support(a)&_support(b)):return True
    if a[0]==b[0]=='R':return not ((a[1]&b[2]).bit_count()+(a[2]&b[1]).bit_count())&1
    if b[0]=='R':a,b=b,a
    if a[0]=='R':
        _,x,z,_=a;p=Pauli(x,z,(x&z).bit_count())
        return conjugate_forward(p,b[0],*b[1:])==p
    if a==b:return True
    if a[0] in ('CX','CNOT') and b[0] in ('CX','CNOT'):
        return a[1]!=b[2] and b[1]!=a[2]
    wires=list(_bits(_support(a)|_support(b)));idx={v:i for i,v in enumerate(wires)}
    x=(a[0],*(idx[i] for i in a[1:]));y=(b[0],*(idx[i] for i in b[1:]))
    return signed_tableau(len(wires),(x,y))==signed_tableau(len(wires),(y,x))


def commutation_order(n,program,*,mode='cluster',window=96):
    program=tuple(program);compile_continuous(n,program,fold=False)
    if mode not in ('cluster','mono_first','mono_last','star') or type(window) is not int or not 1<=window<=256:raise ValueError('frontier bounds')
    out=[];checks=edges=swaps=0
    for start in range(0,len(program),window):
        part=program[start:start+window];k=len(part);incoming=[0]*k;after=[[] for _ in part];deps=[]
        for j in range(k):
            for i in range(j):
                checks+=1
                if not _commutes(part[i],part[j]):incoming[j]+=1;after[i].append(j);deps.append((i,j));edges+=1
        ready={i for i,v in enumerate(incoming) if not v};order=[];last=None
        while ready:
            def key(i):
                row=part[i];mono=_eligible(row)
                match=last is not None and row[0] in ('CX','CNOT') and last[0] in ('CX','CNOT') and (row[1]==last[1] or row[2]==last[2])
                cluster=last is not None and _eligible(last)==mono
                if mode=='mono_first':priority=(not mono,not match)
                elif mode=='mono_last':priority=(mono,not match)
                elif mode=='star':priority=(not match,not cluster,not mono)
                else:priority=(not cluster,not match,not mono)
                return (priority,i)
            i=min(ready,key=key);ready.remove(i);order.append(i);last=part[i]
            for j in after[i]:
                incoming[j]-=1
                if incoming[j]==0:ready.add(j)
        loc={i:j for j,i in enumerate(order)}
        if len(loc)!=k or any(loc[i]>=loc[j] for i,j in deps):raise ArithmeticError('commutation certificate')
        swaps+=sum(loc[i]>loc[j] for j in range(k) for i in range(j))
        out.extend(part[i] for i in order)
    return {'program':tuple(out),'pair_checks':checks,'ordering_edges':edges,'commuting_inversions':swaps}


def frontier_candidates(n,program,*,window=96,exact_cap=0):
    """Portfolio of certified whole-unitary reorder/affine/star routes."""
    out={};program=tuple(program)
    for mode in ('cluster','mono_first','mono_last','star'):
        a=commutation_order(n,program,mode=mode,window=window)
        b=affine_phase_candidates(n,a['program'],exact_cap=exact_cap)
        for m,row in b.items():
            prefix=f'{mode}_{m}'
            out[prefix]={'program':row['program'],'order':{k:v for k,v in a.items() if k!='program'},'affine_blocks':row['blocks']}
            if m.endswith('depth'):
                c=parallel_stars(n,row['program'])
                out[prefix+'_parallel']={**out[prefix],'program':c['program'],'star_blocks':c['blocks']}
    return out
