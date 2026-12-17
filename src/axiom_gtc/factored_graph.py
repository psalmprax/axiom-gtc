"""Bounded exact compressed activation DAG; no dense intermediates."""
from .factored_activation import FactoredActivation
def execute_factored(inputs,nodes,outputs):
    if type(inputs) is not tuple or not 1<=len(inputs)<=16 or any(type(a) is not FactoredActivation for a in inputs) or type(nodes) is not tuple or len(nodes)>128 or type(outputs) is not tuple or not 1<=len(outputs)<=16:raise ValueError('graph budget')
    v=list(inputs);peak=sum(a.stored_coefficients for a in v)
    for op,a,b in nodes:
        if type(a) is not int or not 0<=a<len(v):raise ValueError('graph dependency')
        if op=='linear':z=v[a].linear(b)
        elif op in ('add','mul') and type(b) is int and 0<=b<len(v):z=v[a].add(v[b]) if op=='add' else v[a].hadamard(v[b])
        else:raise ValueError('unsupported graph operation')
        v.append(z);peak=max(peak,sum(a.stored_coefficients for a in v))
        if peak>2000000:raise ValueError('graph coefficient budget')
    if any(type(i) is not int or not 0<=i<len(v) for i in outputs):raise ValueError('graph output')
    return tuple(v[i] for i in outputs),{'peak_live_coefficients':peak,'dense_intermediates':0}
