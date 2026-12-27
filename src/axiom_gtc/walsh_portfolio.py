"""Select R13 bounded-width signed Walsh when prior branch work provably explodes."""
from .exact_pauli_exponential import Pauli,clean
from .hybrid_hamiltonian import factor_groups,group_basis
from .nullspace_portfolio import compile_portfolio
from .signed_walsh_trellis import SignedWalshHamiltonian


def compile_walsh_portfolio(n,terms,initial=0,max_dimension=4096,max_nullity=12,work_cap=5_000_000,max_width=12):
    if type(n)!=int or not 1<=n<=256 or type(initial)!=int or not 0<=initial<1<<n:raise ValueError('domain')
    if type(max_dimension)!=int or not 1<=max_dimension<=4096 or type(max_nullity)!=int or not 0<=max_nullity<=16:raise ValueError('legacy dimension/nullity cap')
    if type(work_cap)!=int or not 1<=work_cap<=50_000_000 or type(max_width)!=int or not 1<=max_width<=16:raise ValueError('work/width cap')
    terms=list(terms)
    if len(terms)>512:raise ValueError('term cap')
    table_cap=min(work_cap,1_000_000);d=clean([(Pauli(x,z),w) for w,x,z in terms]);commuting=not any(p.anticommutes(q) for i,p in enumerate(d) for q in list(d)[i+1:]);failures=[]
    if commuting and len(terms)<=512:
        gs=factor_groups({p:w for p,w in d.items() if p.x});stats=[(len(g),len(group_basis(g))) for g in gs];high=any(m-r>max_nullity and (1<<r)>max_dimension for m,r in stats)
        branch_work=sum((1<<(m-r))*m for m,r in stats)
        if high or any(m-r>=6 and r>=7 for m,r in stats):
            try:
                h=SignedWalshHamiltonian(n,terms,initial,max_width,table_cap=table_cap)
                if high or branch_work>=8*h.work:
                    return h,{'route':'R13-signed-Walsh','decision':'connected component exceeds both prior rank and nullity caps' if high else 'estimated bounded contraction work at least 8x lower than coherent path visits','component_term_rank':stats,'legacy_path_term_visits':branch_work,'walsh_table_work':h.work}
                failures.append('legacy work estimate preferred')
            except ValueError as exc:failures.append(str(exc))
    try:
        h,receipt=compile_portfolio(n,terms,initial,max_dimension,max_nullity,work_cap);return h,{**receipt,'r13_refusal':failures}
    except ValueError as exc:
        if not commuting:raise
        h=SignedWalshHamiltonian(n,terms,initial,max_width,table_cap=table_cap);return h,{'route':'R13-signed-Walsh','decision':'legacy portfolio refused','legacy_refusal':str(exc)}
