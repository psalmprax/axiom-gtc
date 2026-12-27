"""Query-specialized exact compiler portfolio with legacy temporal fallback.

The new affine chart admits Clifford+T/CCZ/CCX (the exact H-CCZ-H
identity). The temporal route remains available for affine width/work refusal.
For short circuits or one-shot small queries the legacy engine is preferred;
large or reused basis queries try the affine plan first.
"""
from .exact_affine_path_batch import AffinePathBatchSimulator,_ARITY
from .exact_separator_tensor import SeparatorTensorSimulator,SeparatorLimit


def basis_query_portfolio(n,circuit,indices,initial=0,*,max_table_entries=65536,max_live_entries=262144,max_work=20_000_000):
    circuit=list(circuit);limits=dict(max_table_entries=max_table_entries,max_live_entries=max_live_entries,max_work=max_work);indices=list(indices)
    if type(n)!=int or not 1<=n<=256 or type(initial)!=int or not 0<=initial<1<<n:raise ValueError('initial basis domain')
    if len(indices)>4096 or any(type(i)!=int or not 0<=i<1<<n for i in indices):raise ValueError('basis query budget/domain')
    affine=all(g and type(g[0]) is str and g[0].upper() in _ARITY for g in circuit);fail=[]
    if affine and (n>=16 or len(indices)>=8 or initial):
        try:
            h=AffinePathBatchSimulator(n,circuit,initial,**limits);return h.basis_amplitudes(indices),{'route':'R14-affine-path','metrics':h.metrics(),'certificate':h.certificate()}
        except SeparatorLimit as exc:fail.append(str(exc))
    try:
        h=SeparatorTensorSimulator(n,**limits);h.run([('X',i) for i in range(n) if initial>>i&1]);h.run(circuit);v=[h.basis_amplitude(i) for i in indices];return v,{'route':'R13-temporal-separator','metrics':h.metrics(),'affine_refusal':fail,'reason':'small/unsupported/affine refusal'}
    except SeparatorLimit as exc:
        if not affine or fail:raise
        h=AffinePathBatchSimulator(n,circuit,initial,**limits);return h.basis_amplitudes(indices),{'route':'R14-affine-path','metrics':h.metrics(),'certificate':h.certificate(),'legacy_refusal':str(exc)}
