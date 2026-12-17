"""Bounded exact integer compressed DAG with independent dense replay.

Nodes reference earlier nodes. A single input uses FactoredActivation.
Linear, add and Hadamard retain factors; rank-budget violation is explicit.
"""
from dataclasses import dataclass
from .factored_activation import FactoredActivation
from .linear_circuit import synthesize_linear
from .compiled_circuit import CompiledLinearCircuit

@dataclass(frozen=True)
class GraphNode:
    op:str
    a:int
    b:object

class FactoredGraph:
    def __init__(self,nodes,outputs):
        if type(nodes) is not tuple or not 1<=len(nodes)<=64 or type(outputs) is not tuple or not 1<=len(outputs)<=16:raise ValueError('graph budget')
        for i,node in enumerate(nodes,1):
            if type(node) is not GraphNode or node.op not in ('linear','add','hadamard') or type(node.a) is not int or not 0<=node.a<i:raise ValueError('graph topology')
            if node.op=='linear':
                if type(node.b) is not tuple or not 1<=len(node.b)<=256 or any(type(r) is not tuple or not 1<=len(r)<=256 or any(type(v) is not int or v.bit_length()>64 for v in r) for r in node.b):raise ValueError('graph weight')
            elif type(node.b) is not int or not 0<=node.b<i:raise ValueError('graph topology')
        if any(type(i) is not int or not 0<=i<=len(nodes) for i in outputs):raise ValueError('output topology')
        self.nodes=nodes;self.outputs=outputs
    def apply(self,x):
        if type(x) is not FactoredActivation:raise ValueError('factored input')
        z=[x]
        for n in self.nodes:
            a=z[n.a];z.append(a.linear(n.b) if n.op=='linear' else a.add(z[n.b]) if n.op=='add' else a.hadamard(z[n.b]))
        return tuple(z[i] for i in self.outputs)
    def verify(self,x,outputs):
        if type(x) is not FactoredActivation or type(outputs) is not tuple or len(outputs)!=len(self.outputs):return False
        z=[x.materialize()]
        for n in self.nodes:
            a=z[n.a]
            if n.op=='linear':
                if any(len(w)!=len(a[0]) for w in n.b):return False
                z.append(tuple(tuple(sum(u*v for u,v in zip(row,w)) for w in n.b) for row in a))
            else:
                b=z[n.b]
                if len(a)!=len(b) or len(a[0])!=len(b[0]):return False
                z.append(tuple(tuple(u+v if n.op=='add' else u*v for u,v in zip(ar,br)) for ar,br in zip(a,b)))
        return all(type(a) is FactoredActivation and a.materialize()==z[i] for a,i in zip(outputs,self.outputs))

class SharedProjectionProgram:
    """One persistent compiled native program for parallel exact projections.

    A shared coefficient dictionary is discovered across all output rows,
    including different layers that consume the same input. No claim for
    sequential nonlinear layers or arbitrary transformer graphs.
    """
    def __init__(self,weights,*,host_tuned=False):
        import numpy as np
        if type(weights) not in (tuple,list) or not 1<=len(weights)<=16 or any(type(w) is not np.ndarray or w.dtype!=np.int8 or w.ndim!=2 or min(w.shape)<1 for w in weights) or any(w.shape[1]!=weights[0].shape[1] for w in weights):raise ValueError('shared projection domain')
        if sum(w.shape[0] for w in weights)>128 or weights[0].shape[1]>128:raise ValueError('shared projection budget')
        self.sizes=tuple(w.shape[0] for w in weights);w=np.concatenate(weights)
        self.certificate=synthesize_linear(w);self.program=CompiledLinearCircuit(w,self.certificate,host_tuned=host_tuned)
        self.separate_ops=sum(synthesize_linear(a).operations for a in weights)
        self.shared_ops=self.certificate.operations
    def apply(self,x):
        import numpy as np
        return tuple(np.split(self.program.apply(x),np.cumsum(self.sizes)[:-1],axis=1))
    def close(self):self.program.close()
