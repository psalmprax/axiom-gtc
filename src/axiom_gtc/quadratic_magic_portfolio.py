"""Deterministic exact query portfolio preserving the R14 temporal/affine routes."""
from .exact_quadratic_magic import QuadraticMagicSimulator
from .affine_path_portfolio import basis_query_portfolio as legacy
from .exact_separator_tensor import SeparatorLimit


def basis_query_portfolio(n,circuit,indices,initial=0,*,max_table_entries=65536,max_live_entries=262144,max_work=20_000_000,max_magic_rank=16,max_inert=2048):
    if type(n)!=int or not 1<=n<=256 or type(initial)!=int or not 0<=initial<1<<n:raise ValueError('basis domain')
    if any(type(x)!=int for x in (max_table_entries,max_live_entries,max_work,max_magic_rank,max_inert)) or not(2<=max_table_entries<=1048576 and max_table_entries<=max_live_entries<=4194304 and 1<=max_work<=1000000000 and 0<=max_magic_rank<=20 and 1<=max_inert<=4096):raise ValueError('resource cap')
    g=list(circuit);indices=list(indices)
    if len(indices)>4096 or any(type(i)!=int or not 0<=i<1<<n for i in indices):raise ValueError('basis query cap/domain')
    q=None;fail=[]
    # High non-Clifford gate count plus few explicit multiwire phase gates is
    # a conservative prior for the established low-width circuit route.
    # This selector is only a preference: a legacy refusal still tries Gauss.
    names=[p[0].upper() for p in g if isinstance(p,(tuple,list)) and p and type(p[0]) is str];magic=sum(x in ('T','TDG') for x in names);interphase=sum(x in ('CZ','CCZ','CCX') for x in names)
    prefer_legacy=magic>2*max_magic_rank and interphase<n//2
    if prefer_legacy:
        try:
            v,r=legacy(n,g,indices,initial,max_table_entries=max_table_entries,max_live_entries=max_live_entries,max_work=max_work);return v,{**r,'r15_refusal':[],'r15_selection':'legacy-first heuristic: many T gates, few explicit multiwire phase gates'}
        except SeparatorLimit as exc:fail.append('legacy-first: '+str(exc))
    if n>=12 or len(indices)>=8 or prefer_legacy:
        try:
            q=QuadraticMagicSimulator(n,g,initial,max_magic_rank=max_magic_rank,max_inert=max_inert,max_work=max_work,max_active_work=max_work)
            if q.j>=4 and q.k<=max(1,q.free//2):
                v=q.basis_amplitudes(indices);return v,{'route':'R15-quadratic-magic','decision':'at least four exact inactive variables and magic rank at most half the free paths','metrics':q.metrics(),'certificate':q.certificate()}
            fail.append('insufficient rank reduction; preserve R14')
        except SeparatorLimit as exc:fail.append(str(exc))
    try:
        v,receipt=legacy(n,g,indices,initial,max_table_entries=max_table_entries,max_live_entries=max_live_entries,max_work=max_work);return v,{**receipt,'r15_refusal':fail}
    except SeparatorLimit as exc:
        if q is None:raise
        v=q.basis_amplitudes(indices);return v,{'route':'R15-quadratic-magic','decision':'R14 resource refusal','legacy_refusal':str(exc),'metrics':q.metrics(),'certificate':q.certificate()}
