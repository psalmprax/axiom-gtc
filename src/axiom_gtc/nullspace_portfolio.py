"""Deterministic resource-aware route selection, preserving the R11 winner on small sectors."""
from axiom_gtc.exact_pauli_exponential import Pauli,clean
from .hybrid_hamiltonian import factor_groups,group_basis,HybridHamiltonian
from .hierarchical_quotient import HierarchicalQuotientHamiltonian

def compile_portfolio(n,terms,initial=0,max_dimension=4096,max_nullity=12,work_cap=5_000_000):
    if type(n)!=int or not 1<=n<=256:raise ValueError('width')
    d=clean([(Pauli(x,z),w) for w,x,z in terms]);groups=factor_groups({p:w for p,w in d.items() if p.x or any(p.anticommutes(q) for q in d)})
    ranks=[len(group_basis(g)) for g in groups];largest=max(ranks,default=0)
    # Small bounded sectors: mature R11 avoids query overhead. Large sectors:
    # try local-kernel factors, fall back to prior exact route if cap rejects.
    route='R11-independent-factor';reasons=[]
    if largest>=7:
        try:
            h=HierarchicalQuotientHamiltonian(n,terms,initial,max_dimension,max_nullity,work_cap)
            if h.certificate()['total_nullity']>0:
                return h,{'route':'R12-hierarchical-nullspace','largest_merged_x_rank':largest,'decision':'large merged sector with local dependent paths'}
            reasons.append('no nullity; prior direct factor route preferred')
        except ValueError as e:reasons.append(str(e))
    try:return HybridHamiltonian(n,terms,initial,max_dimension),{'route':route,'largest_merged_x_rank':largest,'decision':'small or direct-sum merged sectors','r12_refusal':reasons}
    except ValueError as e:
        h=HierarchicalQuotientHamiltonian(n,terms,initial,max_dimension,max_nullity,work_cap)
        return h,{'route':'R12-hierarchical-nullspace','largest_merged_x_rank':largest,'decision':'R11 resource cap','r11_refusal':str(e)}
