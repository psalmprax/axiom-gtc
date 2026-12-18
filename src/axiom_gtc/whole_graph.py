"""Frozen, side-effect-restricted FX common subexpression and weight sharing."""
def compile_shared_graph(model, *, input_width=None, input_radius=None):
    """Optionally require a whole-output binary32 error certificate."""
    if (input_width is None) != (input_radius is None):
        raise ValueError('supply both input width and radius')
    import torch,copy,operator
    nn=torch.nn
    if not isinstance(model,nn.Module) or any(m.training or m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks for m in model.modules()) or any(p.requires_grad for p in model.parameters()):raise ValueError('require frozen eval graph')
    g=torch.fx.symbolic_trace(copy.deepcopy(model));nodes=list(g.graph.nodes)
    if len(nodes)>1024:raise ValueError('graph size budget')
    allowed=(operator.add,operator.mul,torch.add,torch.mul,torch.relu,torch.sigmoid,torch.nn.functional.gelu,torch.nn.functional.relu)
    for node in nodes:
        if node.op=='call_module':
            m=g.get_submodule(node.target)
            if type(m) not in (nn.Linear,nn.ReLU,nn.GELU,nn.Identity) or getattr(m,'inplace',False):raise ValueError('unsupported graph module')
        elif node.op=='call_function':
            if node.target not in allowed or node.kwargs:raise ValueError('unsupported graph operation')
        elif node.op not in ('placeholder','output'):raise ValueError('unsupported graph node')
    from .graph_verifier import expression_signature
    signature = expression_signature(g)
    source = None if input_width is None else copy.deepcopy(g)
    canonical=[];seen={};shared=elided=0
    for node in nodes:
        if not node.op=='call_module':continue
        m=g.get_submodule(node.target)
        if type(m) is not nn.Linear:continue
        if m.weight.numel()>4000000 or not torch.isfinite(m.weight).all().item() or (m.bias is not None and not torch.isfinite(m.bias).all().item()):raise ValueError('invalid linear weights')
        match=next((name for name,other in canonical if m.weight.dtype==other.weight.dtype and m.weight.device==other.weight.device and torch.equal(m.weight,other.weight) and ((m.bias is None and other.bias is None) or (m.bias is not None and other.bias is not None and torch.equal(m.bias,other.bias)))),None)
        if match is None:canonical.append((node.target,m));match=node.target
        elif match!=node.target:node.target=match;shared+=1
        if len(node.args)!=1 or node.kwargs or not isinstance(node.args[0],torch.fx.Node):continue
        key=(match,node.args[0])
        if key in seen:node.replace_all_uses_with(seen[key]);g.graph.erase_node(node);elided+=1
        else:seen[key]=node
    g.delete_all_unused_submodules();g.graph.lint();g.recompile()
    if expression_signature(g) != signature:
        raise ValueError('shared graph verification failed')
    report = {'shared_calls':shared,'elided_linears':elided,'expression_sha256':signature}
    if source is not None:
        from .fx_roundoff import certify
        report['binary32_certificate'] = certify(source,g,input_width,input_radius)
    return g,report
