"""Certified native-circuit tensor contraction under a bounded live-coefficient cap.

Plan paths on a symbolic circuit network; slice internal binary indices and
contract only one slice at a time. Gate tensors are materialized lazily.
A separate elementwise complex absolute-error ledger propagates input trig
intervals, product/summation uncertainty and slice accumulation rounding.
The planner is heuristic/optional; the fixed cap and work budget fail closed.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import itertools
import numpy as np
from .continuous_heisenberg import PhaseAngle,certified_trig,_up,_down
from .certified_affine_state import _mid_radius,_half,_gamma,_ETA
from .rolling_pauli_frame import rotation_charts,_undo

@dataclass(frozen=True)
class Leaf:
    inds:tuple
    full_inds:tuple
    kind:str
    arg:tuple
    conjugate:bool
    fixed:tuple


def _gate_tensor(kind,arg):
    if kind=='one':return np.array([1.,-1.],complex),np.zeros(2)
    if kind=='measure':
        x,z=arg;v=np.zeros((2,2),complex)
        for b in (0,1):v[b^x,b]=((1j if x and z else 1)*(-1 if z and b else 1))
        return v,np.zeros_like(v,dtype=float)
    if kind=='R':
        x,z,a,k=arg;C,S=certified_trig(_half(a));c,dc=_mid_radius(C);s,ds=_mid_radius(S)
        if not x:
            v=np.empty((2,)*k,complex);e=np.empty((2,)*k,float)
            for i in range(1<<k):
                b=tuple((i>>j)&1 for j in range(k));sg=-1 if (z&i).bit_count()&1 else 1;v[b]=c-1j*s*sg;e[b]=_up(dc+ds)
            return v,e
        v=np.zeros((2,)*(2*k),complex);e=np.zeros_like(v,dtype=float);phase=(1j)**((x&z).bit_count()%4)
        for i in range(1<<k):
            b=tuple((i>>j)&1 for j in range(k));o=tuple(((i^x)>>j)&1 for j in range(k));sg=-1 if (z&i).bit_count()&1 else 1
            v[b+b]=c;e[b+b]=dc;v[o+b]=-1j*s*phase*sg;e[o+b]=ds
        return v,e
    if kind in ('S','SDG','Z'):
        return np.array([1,{'S':1j,'SDG':-1j,'Z':-1}[kind]],complex),np.zeros(2)
    if kind=='CZ':return np.array([[1,1],[1,-1]],complex),np.zeros((2,2))
    if kind=='H':
        h=math.sqrt(.5);rad=max(h-math.nextafter(h,-math.inf),math.nextafter(h,math.inf)-h)
        return np.array([[h,h],[h,-h]],complex),np.full((2,2),rad)
    if kind=='X':return np.array([[0,1],[1,0]],complex),np.zeros((2,2))
    if kind=='Y':return np.array([[0,-1j],[1j,0]],complex),np.zeros((2,2))
    if kind=='R_BRANCH':
        a,phase=arg
        C,S=certified_trig(_half(a));c,dc=_mid_radius(C);s,ds=_mid_radius(S)
        return np.array([c,-1j*s*phase],complex),np.array([dc,ds],float)
    if kind=='R_XOR':
        z,=arg
        v=np.zeros((2,2,2),complex)
        for f,b in itertools.product((0,1),repeat=2):
            v[b^f,b,f]=-1 if z and b and f else 1
        return v,np.zeros_like(v,dtype=float)
    if kind=='R_Z_PHASE':
        return np.array([[1,1],[1,-1]],complex),np.zeros((2,2))
    if kind=='CX_ALIAS':
        # The control output is the very same binary index as its input.
        v=np.zeros((2,2,2),complex)
        for a,b in itertools.product((0,1),repeat=2):v[b^a,a,b]=1
        return v,np.zeros_like(v,dtype=float)
    if kind in ('CX','CNOT','SWAP'):
        v=np.zeros((2,2,2,2),complex)
        for a,b in itertools.product((0,1),repeat=2):
            c,d=(b,a) if kind=='SWAP' else (a,b^a);v[c,d,a,b]=1
        return v,np.zeros_like(v,dtype=float)
    raise ValueError('unsupported tensor gate')


def native_network(n,program,obs,*,basis=0,wire_aliases=False,pauli_factors=False):
    """Two-copy expectation network with symbolic leaves, identity links
    merged at Z readout and fixed computational input indices eliminated.
    """
    if type(wire_aliases) is not bool or type(pauli_factors) is not bool:raise ValueError('network representation mode')
    if type(n) is not int or not 1<=n<=256 or not 0<=basis<1<<n:raise ValueError('scope')
    if len(program)>10000:raise ValueError('gate cap')
    x,z=obs
    if any(type(m) is not int or not 0<=m<1<<n for m in (x,z)):raise ValueError("observable masks")
    raw=[];fixed={};nextid=0;branches=[]
    def edge():
        nonlocal nextid;nextid+=1;return nextid
    def add(ix,kind,arg,conj):raw.append((tuple(ix),kind,arg,conj))
    for conj in (False,True):
        wires=[edge() for _ in range(n)]
        for i,e in enumerate(wires):fixed[e]=(basis>>i)&1
        for row in program:
            op,*w=row
            if op=='R':
                px,pz,a=w;ws=[i for i in range(n) if (px|pz)>>i&1]
                if not ws:continue
                if pauli_factors and (len(ws)>2 or (len(ws)==2 and px)):
                    # exp(-i a P/2) is a rank-two sum of product operators.
                    # Share one binary branch flag across local XOR/phase
                    # factors, rather than materializing a dense 2k tensor.
                    flag=edge()
                    angle=a if isinstance(a,PhaseAngle) else PhaseAngle.radians(a)
                    add([flag],'R_BRANCH',(angle,1j**((px&pz).bit_count()%4)),conj)
                    for q in ws:
                        zq=(pz>>q)&1
                        if px>>q&1:
                            new=edge();add([new,wires[q],flag],'R_XOR',(zq,),conj);wires[q]=new
                        else:
                            add([wires[q],flag],'R_Z_PHASE',(),conj)
                    continue
                if len(ws)>2:
                    root,gates,shape=min(rotation_charts(px,pz),key=lambda p:len(p[1]));ops=gates+(('R',0,1<<root,a),)+_undo(gates)
                else:ops=(row,)
            else:ops=(row,)
            for op,*w in ops:
                if op=='R':
                    px,pz,a=w;ws=[i for i in range(n) if (px|pz)>>i&1];pack=lambda m:sum(1<<j for j,i in enumerate(ws) if m>>i&1);arg=pack(px),pack(pz),a if isinstance(a,PhaseAngle) else PhaseAngle.radians(a),len(ws);diag=not px
                else:ws=w;arg=();diag=op in ('S','SDG','Z','CZ')
                if not ws:continue
                if wire_aliases and op in ('CX','CNOT'):
                    c,t=ws
                    new=edge();add([new,wires[c],wires[t]],'CX_ALIAS',(),conj);wires[t]=new
                    continue
                if wire_aliases and op=='SWAP':
                    a,b=ws;wires[a],wires[b]=wires[b],wires[a]
                    continue
                if diag:add([wires[i] for i in ws],op,arg,conj);continue
                new=[edge() for i in ws];add(new+[wires[i] for i in ws],op,arg,conj)
                for i,e in zip(ws,new):wires[i]=e
        branches.append(wires)
    ket,bra=branches;replace={}
    for i in range(n):
        if x>>i&1:add([bra[i],ket[i]],'measure',(1,(z>>i)&1),False)
        else:
            a,b=bra[i],ket[i];replace[a]=b
            if a in fixed:
                if b in fixed and fixed[a]!=fixed[b]:return None
                fixed[b]=fixed[a]
            if z>>i&1:add([b],'one',(),False)
    leaves=[]
    for ix,kind,arg,conj in raw:
        f=tuple(replace.get(i,i) for i in ix);sel=tuple(fixed.get(i,None) for i in f);inds=tuple(i for i,s in zip(f,sel) if s is None)
        if len(set(inds))!=len(inds):raise ValueError('repeated leaf index')
        leaves.append(Leaf(inds,f,kind,arg,conj,sel))
    return tuple(leaves)


def _materialize(leaf,slice_values):
    center,err=_gate_tensor(leaf.kind,leaf.arg)
    if leaf.conjugate:center=center.conj()
    sl=tuple(v if v is not None else slice_values.get(i,slice(None)) for i,v in zip(leaf.full_inds,leaf.fixed));return np.asarray(center[sl]),np.asarray(err[sl])


def _abs_upper(a):
    # Directed nonnegative square/add/sqrt. No dependence on hypot libm.
    r=np.abs(a.real);i=np.abs(a.imag)
    p=np.nextafter(r*r,np.inf);q=np.nextafter(i*i,np.inf)
    return np.nextafter(np.sqrt(np.nextafter(p+q,np.inf)),np.inf)


def _contract(a,ai,b,bi,oi):
    labels={s:i for i,s in enumerate(dict.fromkeys((*ai,*bi)))}
    ia=[labels[s] for s in ai];ib=[labels[s] for s in bi];out=[labels[s] for s in oi];k=1<<len((set(ai)|set(bi))-set(oi))
    x,ex=a;y,ey=b
    def dot(u,v):return np.einsum(u,ia,v,ib,out,optimize=False)
    center=dot(x,y);ax=_abs_upper(x);ay=_abs_upper(y)
    # Nonnegative reduction gamma covers products and any order of k terms.
    inflate=_up(1.+2*_gamma(4*k+16))
    def updot(u,v):return np.nextafter(dot(u,v)*inflate+16*k*_ETA,np.inf)
    e=updot(ex,ay);e=np.nextafter(e+updot(ax,ey),np.inf);e=np.nextafter(e+updot(ex,ey),np.inf)
    numeric=np.nextafter(updot(ax,ay)*_gamma(16*k+32)+64*k*_ETA,np.inf)
    e=np.nextafter(e+numeric,np.inf)
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(e)):raise ArithmeticError('nonfinite contraction')
    return center,e


def _plan_metadata(tree,leaves):
    # Cotengra may canonicalize labels; map its leaf inputs to original ids.
    mapping={}
    for leaf,inds in zip(leaves,tree.inputs):
        for a,b in zip(inds,leaf.inds):
            if a in mapping and mapping[a]!=b:raise ArithmeticError('index canonicalization')
            mapping[a]=b
    sliced=tuple(mapping[i] for i in tree.sliced_inds)
    children={p:(a,b) for p,a,b in tree.traverse()};indices={i:tuple(mapping[x] for x in tree.get_inds(i)) for i in range(len(leaves))}
    for p,a,b in tree.traverse():indices[p]=tuple(mapping[x] for x in tree.get_inds(p))
    # Cost the actual evaluator's live slots including center/radius pairs,
    # absolute-value scratch and output error terms. For NumPy contraction
    # scratch slots we count conservatively, not only largest tensor size.
    info={};order={}
    def visit(i):
        if i not in children:
            size=1<<len(indices[i]);full=1<<len(leaves[i].full_inds);info[i]=(size,full+size);return info[i]
        a,b=children[i];sa,pa=visit(a);sb,pb=visit(b);size=1<<len(indices[i]);join=2*(sa+sb)+4*size
        left=max(pa,sa+pb,join);right=max(pb,sb+pa,join);order[i]=(a,b) if left<=right else (b,a);info[i]=(size,min(left,right));return info[i]
    size,peak=visit(tree.root)
    return {'sliced':sliced,'children':children,'indices':indices,'order':order,'root':tree.root,'peak_slots':peak,'leaf_count':len(leaves)}


def plan_network(leaves,*,coefficient_cap=512,max_flops=100_000_000,max_slices=65536,methods=('greedy','random-greedy'),target_sizes=(256,128,64,32),optimizer_seed=None):
    if optimizer_seed is not None and type(optimizer_seed) is not int:raise ValueError("optimizer seed")
    # A fully fixed scalar leaf does not need a path planner. Cotengra's
    # singleton root convention differs from its ordinary leaf numbering.
    if len(leaves)==1 and not leaves[0].inds:
        peak=(1<<len(leaves[0].full_inds))+1
        if peak>coefficient_cap or max_flops<0 or max_slices<1:
            return {'admitted':False,'reason':'no bounded scalar plan','attempts':[]}
        return {'admitted':True,'sliced':(),'children':{},'indices':{0:()},
                'order':{},'root':0,'leaf_count':1,'peak_slots':peak,
                'estimated_flops':0,'slice_count':1,'attempts':[]}
    try:import cotengra as ctg
    except ImportError:return {"admitted":False,"reason":"optional cotengra planner unavailable","attempts":[]}
    inputs=[l.inds for l in leaves];sizes={i:2 for row in inputs for i in row};best=None;attempts=[]
    for method in methods:
        try:
            opt=ctg.RandomGreedyOptimizer(seed=optimizer_seed,parallel=False) if method=='random-greedy' and optimizer_seed is not None else method
            tree=ctg.array_contract_tree(inputs,(),sizes,optimize=opt)
        except Exception as e:attempts.append({'method':method,'error':str(e)[:200]});continue
        for target in target_sizes:
            try:
                t=tree.slice(target_size=target,max_repeats=8,seed=71);flops=int(t.total_flops());slices=int(t.nslices);meta=_plan_metadata(t,leaves);peak=meta['peak_slots']
            except (RecursionError,ValueError,ArithmeticError,MemoryError) as e:
                attempts.append({'method':method,'target':target,'error':type(e).__name__});continue
            attempts.append({'method':method,'target':target,'slices':slices,'flops':flops,'peak_slots':peak})
            if peak>coefficient_cap or flops>max_flops or slices>max_slices:continue
            if best is None or (flops,peak,slices)<best[0]:best=((flops,peak,slices),meta)
    if best is None:return {'admitted':False,'reason':'no bounded contraction plan','attempts':attempts}
    _,meta=best;return {'admitted':True,**meta,'estimated_flops':best[0][0],'slice_count':best[0][2],'attempts':attempts}


def execute_network(leaves,plan,*,tolerance=1e-6):
    if not plan['admitted']:return {'admitted':False,'lower':-1.,'upper':1.,'reason':plan['reason'],'attempts':plan['attempts']}
    idx=plan['indices'];children=plan['children'];order=plan['order'];root=plan['root'];sliced=plan['sliced'];lo=hi=0.;ilo=ihi=0.
    for bits in itertools.product((0,1),repeat=len(sliced)):
        assignment=dict(zip(sliced,bits))
        def visit(i):
            if i not in children:
                leaf=leaves[i];v,e=_materialize(leaf,assignment)
                original=tuple(j for j in leaf.inds if j not in assignment)
                perm=tuple(original.index(j) for j in idx[i])
                return v.transpose(perm),e.transpose(perm)
            a,b=order[i];av=visit(a);bv=visit(b);return _contract(av,idx[a],bv,idx[b],idx[i])
        v,e=visit(root);v=complex(v);e=float(e)
        lo=_down(lo+_down(v.real-e));hi=_up(hi+_up(v.real+e));ilo=_down(ilo+_down(v.imag-e));ihi=_up(ihi+_up(v.imag+e))
    if not ilo<=0<=ihi:raise ArithmeticError('expectation imaginary certificate')
    lo=max(-1.,lo);hi=min(1.,hi)
    if lo>hi:raise ArithmeticError('empty physical interval')
    return {'admitted':hi-lo<=tolerance,'lower':lo,'upper':hi,'estimate':lo+(hi-lo)/2,'diameter':_up(hi-lo) if hi!=lo else 0.,'imaginary_interval':(ilo,ihi),'peak_coefficient_slots':plan['peak_slots'],'slices':plan['slice_count'],'estimated_flops':plan['estimated_flops'],'attempts':plan['attempts'],'plan_certificate':{k:plan[k] for k in ('sliced','children','indices','order','root','leaf_count','peak_slots')}}


def certified_sliced_expectation(n,program,obs,*,basis=0,coefficient_cap=512,tolerance=1e-6,max_flops=100_000_000,wire_aliases=False):
    if type(coefficient_cap) is not int or not 1<=coefficient_cap<=1<<20:raise ValueError('coefficient cap')
    leaves=native_network(n,program,obs,basis=basis,wire_aliases=wire_aliases)
    if leaves is None:return {'admitted':True,'lower':0.,'upper':0.,'estimate':0.,'diameter':0.,'peak_coefficient_slots':0,'slices':0,'reason':'incompatible fixed wire'}
    if not leaves:return {'admitted':True,'lower':1.,'upper':1.,'estimate':1.,'diameter':0.,'peak_coefficient_slots':0,'slices':0}
    plan=plan_network(leaves,coefficient_cap=coefficient_cap,max_flops=max_flops);return execute_network(leaves,plan,tolerance=tolerance)
