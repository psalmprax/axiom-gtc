"""Structural verification of frozen FX sharing and pure CSE.

Rebuild the expression DAG independently of node names, sharing decisions
and compiler counters. Equal signatures establish equal output expressions,
not equality of storage aliases, runtime rounding or arbitrary Python code.
"""
import hashlib
import operator
import struct


def expression_signature(graph):
    import torch
    from torch import nn
    from torch.fx import GraphModule, Node

    if not isinstance(graph, GraphModule) or len(graph.graph.nodes) > 1024:
        raise ValueError("FX graph budget")
    graph.graph.lint()
    funcs = {operator.add:'add', operator.mul:'mul', torch.add:'torch.add',
             torch.mul:'torch.mul', torch.relu:'relu', torch.sigmoid:'sigmoid',
             nn.functional.gelu:'gelu', nn.functional.relu:'functional.relu'}
    values = {}
    seen = {}
    inputs = []
    output = None

    def tensor(t):
        if t is None:
            return None
        if (t.requires_grad or t.layout != torch.strided or not t.is_floating_point()
                or t.numel() > 4_000_000 or not torch.isfinite(t).all().item()):
            raise ValueError("unsupported parameter")
        raw = t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        return (str(t.dtype),str(t.device),tuple(t.shape),hashlib.sha256(raw).digest())

    def arg(x):
        if isinstance(x, Node):
            return ('node', values[x])
        if type(x) in (int, bool, type(None), str):
            return (type(x).__name__,x)
        if type(x) is float:
            return ('float',struct.pack('!d',x))
        if isinstance(x,(tuple,list)):
            return ('tuple' if isinstance(x,tuple) else 'list',tuple(map(arg,x)))
        raise ValueError("unsupported expression argument")

    for node in graph.graph.nodes:
        if node.kwargs or output is not None:
            raise ValueError("unsupported graph form")
        if node.op == 'placeholder':
            inputs.append((node.target,arg(node.args)))
            label = ('input',len(inputs))
        elif node.op == 'call_function' and node.target in funcs:
            if node.target is nn.functional.relu and len(node.args) != 1:
                raise ValueError("potentially mutating ReLU")
            label = ('function',funcs[node.target])
        elif node.op == 'call_module':
            m = graph.get_submodule(node.target)
            if (m.training or m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                    or m._backward_pre_hooks or 'forward' in vars(m)):
                raise ValueError("stateful module")
            if m not in seen:
                if type(m) is nn.Linear:
                    seen[m] = ('linear',tensor(m.weight),tensor(m.bias))
                elif type(m) is nn.GELU:
                    seen[m] = ('gelu',m.approximate)
                elif type(m) is nn.Identity or type(m) is nn.ReLU and not m.inplace:
                    seen[m] = (type(m).__name__,)
                else:
                    raise ValueError("unsupported module")
            label = ('module',seen[m])
        elif node.op == 'output':
            output = arg(node.args)
            continue
        else:
            raise ValueError("unsupported expression")
        values[node] = hashlib.sha256(repr((label,arg(node.args))).encode()).digest()
    if output is None:
        raise ValueError("missing output")
    return hashlib.sha256(repr((inputs,output)).encode()).hexdigest()


def verify_shared_graph(source, result):
    signature = expression_signature(source)
    if signature != expression_signature(result):
        raise ValueError("graph output expressions differ")
    return signature
