"""Optional Linux process containment for the existing native kernels.

This limits a trusted local worker, not a hostile-code security sandbox. The
caller still owns its Python objects and must trust the shared library.
"""
import json
import os
import signal
import math
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from .bounds import bounded_items, budget, exact, MAX_BITS, MAX_ENTRIES
from .core import ChainPlan, _shape
from .live import PlannerSearchLimit, LiveChainPlan, MAX_LIVE_ENTRIES, _matrix_dimensions
from .tensor import Tensor
from .sparse import SparseTensor, _contract_arguments
from .native import NativeEngine, NativeOutputLimit, MAX_PLANNER_CANDIDATES, MAX_PLANNER_STATES


class NativeWorkerError(RuntimeError):
    """The worker failed, exceeded a limit, or returned an invalid response."""


def _limit(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'invalid {name}')
    return value


def _write_json(file, value, cap):
    size = 0
    for chunk in json.JSONEncoder(separators=(',', ':'), allow_nan=False).iterencode(value):
        data = chunk.encode('ascii')
        size += len(data)
        if size > cap:
            raise ValueError('worker transfer budget exceeded')
        file.write(data)
    file.flush()
    file.seek(0)


# Only these operations may be dispatched by the generic worker protocol.
# Contraction retains its own shape-validated path.
_OPERATIONS = frozenset(('valuation','padic_abs','padic_ring','padic_ball','padic_ball_op','crt','crt_recover','rational_reconstruct',
                         'finite_field_rank','smith_invariants','smith_form','planar_cost_interval',
                         'mean_width_bounds','planar_shared_bit_cost','chain_plan','live_chain_plan',
                         'execute_chain','execute_live_chain','contract_sparse'))


def _wire(value, cap, *, input_values=False):
    """Bound aggregate encoded payload before building it; final JSON is also capped.

    Use hexadecimal rational endpoints to avoid decimal digit limits. Only
    plain values cross this trusted-worker boundary; no pickle or executable data.
    """
    used = 0
    def charge(n):
        nonlocal used
        used += n
        if used > cap:
            raise ValueError('worker transfer budget exceeded')
    def visit(x, depth=0):
        if depth > 140:
            raise ValueError('worker nesting limit')
        if type(x) is Fraction:
            if input_values:
                exact(x)
            charge((x.numerator.bit_length()+3)//4 + (x.denominator.bit_length()+3)//4 + 30)
            return {'q':[format(x.numerator,'x'),format(x.denominator,'x')]}
        if type(x) is int:
            if input_values and x.bit_length()>MAX_BITS:
                raise ValueError('coefficient bit budget exceeded')
            charge((x.bit_length()+2)//3+4)
            return x
        if type(x) in (str,float,bool) or x is None:
            if type(x) is float and not math.isfinite(x):
                raise ValueError('nonfinite value')
            if type(x) is str and len(x)>cap:
                raise ValueError('worker transfer budget exceeded')
            charge(len(x)*6+3 if type(x) is str else 32)
            return x
        if type(x) in (list,tuple):
            charge(len(x)+2)
            return [visit(y,depth+1) for y in x]
        if type(x) is dict:
            charge(len(x)+2)
            if any(type(k) is not str for k in x):
                raise TypeError('string keys required')
            for k in x:
                charge(len(k)*6+3)
            return {k:visit(v,depth+1) for k,v in x.items()}
        raise TypeError('worker transport requires plain lists, tuples and scalar values')
    return visit(value)


def _unwire(value):
    if type(value) is list:
        return [_unwire(v) for v in value]
    if type(value) is dict:
        if set(value)=={'q'}:
            a,b=value['q']
            return Fraction(int(a,16),int(b,16))
        return {k:_unwire(v) for k,v in value.items()}
    return value


def _tuple_tree(node):
    if type(node) is int:
        return node
    if type(node) is not list:
        raise ValueError('invalid plan schedule')
    return tuple(_tuple_tree(v) for v in node)


class IsolatedNativeEngine:
    """Process-limited native kernels on Linux; trusted local library only."""
    def __init__(self, library, *, memory_bytes=256*1024**2, cpu_seconds=10,
                 wall_seconds=15, transfer_bytes=8*1024**2,
                 max_planner_candidates=MAX_PLANNER_CANDIDATES,
                 max_planner_states=MAX_PLANNER_STATES):
        if not sys.platform.startswith('linux'):
            raise NotImplementedError('Linux resource limits required')
        self.library = str(Path(library).resolve(strict=True))
        self.memory = _limit(memory_bytes,64*1024**2,4*1024**3,'memory limit')
        self.cpu = _limit(cpu_seconds,1,300,'CPU limit')
        self.transfer = _limit(transfer_bytes,128,64*1024**2,'transfer limit')
        self.candidates = _limit(max_planner_candidates,1,MAX_PLANNER_CANDIDATES,'candidate limit')
        self.states = _limit(max_planner_states,1,MAX_PLANNER_STATES,'state limit')
        if type(wall_seconds) not in (int,float) or not math.isfinite(wall_seconds) or not 0<wall_seconds<=300:
            raise ValueError('invalid wall-clock limit')
        self.wall = wall_seconds

    def contract(self,a,b,axes_a,axes_b,*,max_multiplications=1_000_000):
        if type(a) is not Tensor or type(b) is not Tensor:
            raise TypeError('Tensor operands required')
        aa,ba=tuple(bounded_items(axes_a,len(a.shape))),tuple(bounded_items(axes_b,len(b.shape)))
        for axes,shape in ((aa,a.shape),(ba,b.shape)):
            if any(type(i) is not int or not 0<=i<len(shape) for i in axes) or len(set(axes))!=len(axes):
                raise ValueError('invalid contraction axes')
        if tuple(a.shape[i] for i in aa)!=tuple(b.shape[i] for i in ba):
            raise ValueError('incompatible contraction axes')
        work=budget(max_multiplications)
        # Bound aggregate decimal payload before accumulating its representation.
        used=0
        def encode(t):
            nonlocal used
            values=[]
            for x in t.data:
                s=str(x);used+=len(s)+3
                if used>self.transfer:
                    raise ValueError('worker transfer budget exceeded')
                values.append(s)
            return [t.shape,values]
        payload=[encode(a),encode(b),aa,ba,work]
        data=self._exchange(payload)
        try:
            shape,values=data
            result=Tensor(shape,(Fraction(s) for s in values))
            expected=tuple(n for i,n in enumerate(a.shape) if i not in aa)+tuple(n for i,n in enumerate(b.shape) if i not in ba)
            if result.shape!=expected:
                raise ValueError('unexpected worker output shape')
            return result
        except (ValueError,TypeError,ZeroDivisionError) as e:
            raise NativeWorkerError('invalid worker result') from e

    def contract_sparse(self,a,b,axes_a,axes_b,*,max_multiplications=1_000_000,max_output_entries=MAX_ENTRIES):
        aa,ba,_,_,shape,work,cap=_contract_arguments(a,b,axes_a,axes_b,max_multiplications,max_output_entries)
        result=self._call('contract_sparse',[a.shape,a.entries],[b.shape,b.entries],aa,ba,max_multiplications=work,max_output_entries=cap)
        try:
            value=SparseTensor(*result)
            if value.shape!=shape or len(value.entries)>cap: raise ValueError('unexpected sparse output')
            return value
        except (ValueError,TypeError) as e:
            raise NativeWorkerError('invalid sparse worker result') from e

    def _exchange(self,payload):
        # Isolated Python import path; no shell, no arbitrary executable input.
        root=str(Path(__file__).resolve().parents[1])
        cmd=[sys.executable,'-I','-S','-c',
             'import sys; sys.path.insert(0,sys.argv.pop(1)); from axiom_gtc.isolated import _worker; _worker()',
             root,self.library,str(self.memory),str(self.cpu),str(self.transfer),
             str(self.candidates),str(self.states)]
        with tempfile.TemporaryFile() as inp,tempfile.TemporaryFile() as out:
            _write_json(inp,payload,self.transfer)
            try:
                with subprocess.Popen(cmd,stdin=inp,stdout=out,stderr=subprocess.DEVNULL,
                                      start_new_session=True,env={'PATH':os.defpath,'LC_ALL':'C','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}) as process:
                    try:
                        process.wait(timeout=self.wall)
                    except subprocess.TimeoutExpired:
                        try: os.killpg(process.pid,signal.SIGKILL)
                        except ProcessLookupError: pass
                        process.wait()
                        raise
            except subprocess.TimeoutExpired as e:
                raise NativeWorkerError('native worker exceeded wall-clock limit') from e
            except OSError as e:
                raise NativeWorkerError('could not start native worker') from e
            if process.returncode:
                raise NativeWorkerError(f'native worker failed (exit {process.returncode})')
            out.seek(0);raw=out.read(self.transfer+1)
            if len(raw)>self.transfer:
                raise NativeWorkerError('native worker output exceeded transfer limit')
        try:
            status, data=json.loads(raw)
        except (ValueError,TypeError) as e:
            raise NativeWorkerError('invalid worker response') from e
        if status=='planner_limit':
            raise PlannerSearchLimit('native worker joint planner search budget exceeded')
        if status=='rejected':
            raise ValueError('native worker rejected input or logical budget')
        if status=='overflow':
            raise OverflowError('native worker result not representable')
        if status=='arithmetic':
            raise ArithmeticError('native worker could not certify result')
        if status=='output_limit':
            raise NativeWorkerError('native worker output exceeded transfer limit')
        if status!='ok':
            raise NativeWorkerError('native worker returned an internal error')
        return data

    def _call(self,op,*args,**kwargs):
        if op not in _OPERATIONS:
            raise ValueError('unsupported worker operation')
        payload=_wire({'op':op,'args':args,'kwargs':kwargs},self.transfer,input_values=True)
        data=self._exchange(payload)
        try:
            return _unwire(data)
        except (TypeError,KeyError,ValueError,ZeroDivisionError) as e:
            raise NativeWorkerError('invalid worker result') from e

    def mean_width_bounds(self,points):
        pts=[tuple(bounded_items(p,16)) for p in bounded_items(points,4096)]
        return tuple(self._call('mean_width_bounds',pts))

    def valuation(self,x,p):
        return self._call('valuation',x,p)

    def padic_abs(self,x,p):
        return self._call('padic_abs',x,p)

    def padic_ring(self,a,p,precision,*,operation='reduce',b=None):
        return self._call('padic_ring',a,p,precision,operation=operation,b=b)

    def padic_ball(self,x,p,precision):
        from .padic_ball import _validate
        return _validate(self._call('padic_ball',x,p,precision))

    def padic_ball_op(self,a,operation,b=None):
        from .padic_ball import _validate
        return _validate(self._call('padic_ball_op',a,operation,b))

    def crt(self,residues,moduli):
        return tuple(self._call('crt',bounded_items(residues,128),bounded_items(moduli,128)))

    def crt_recover(self,residues,moduli,lower,upper):
        return self._call('crt_recover',bounded_items(residues,128),bounded_items(moduli,128),lower,upper)

    def rational_reconstruct(self,residue,modulus,numerator_bound,denominator_bound):
        return self._call('rational_reconstruct',residue,modulus,numerator_bound,denominator_bound)

    def finite_field_rank(self,matrix,p,*,max_operations=1_000_000):
        _shape(matrix)
        return self._call('finite_field_rank',matrix,p,max_operations=max_operations)

    def smith_invariants(self,matrix,*,max_minor_work=100_000):
        _shape(matrix)
        return tuple(self._call('smith_invariants',matrix,max_minor_work=max_minor_work))

    def smith_form(self,matrix,*,max_operations=1_000_000):
        m,n=_shape(matrix)
        if max(m,n)>32:
            raise ValueError('Smith dimension budget exceeded')
        result=self._call('smith_form',matrix,max_operations=max_operations)
        if len(result)!=3 or any(len(a)!=r or any(len(row)!=c or any(type(x) is not int for x in row) for row in a) for a,r,c in zip(result,(m,m,n),(n,m,n))):
            raise NativeWorkerError('invalid Smith certificate shape')
        return tuple(tuple(tuple(row) for row in a) for a in result)

    def planar_cost_interval(self,points,d=2,*,precision=40):
        return tuple(self._call('planar_cost_interval',bounded_items(points,4096),d,precision=precision))

    def planar_shared_bit_cost(self,points,d=2):
        return self._call('planar_shared_bit_cost',bounded_items(points,4096),d)

    @staticmethod
    def _decode_plan(data,live):
        try:
            if live:
                dims,work,peak,tree=data
                return LiveChainPlan(tuple(dims),work,peak,_tuple_tree(tree))
            dims,work,tree=data
            return ChainPlan(tuple(dims),work,_tuple_tree(tree))
        except (TypeError,ValueError) as e:
            raise NativeWorkerError('invalid worker plan') from e

    def chain_plan(self,dimensions,*,max_intermediate_entries=None):
        data=self._call('chain_plan',bounded_items(dimensions,129),max_intermediate_entries=max_intermediate_entries)
        return self._decode_plan(data,False)

    def live_chain_plan(self,dimensions,*,objective='joint',max_live_entries=MAX_LIVE_ENTRIES):
        data=self._call('live_chain_plan',bounded_items(dimensions,129),objective=objective,max_live_entries=max_live_entries)
        return self._decode_plan(data,True)

    def execute_chain(self,matrices,*,max_multiplications=1_000_000):
        dims=_matrix_dimensions(matrices)
        value,plan=self._call('execute_chain',matrices,max_multiplications=max_multiplications)
        return self._chain_result(value,plan,dims,False)

    def execute_live_chain(self,matrices,*,objective='joint',max_live_entries=MAX_LIVE_ENTRIES,max_multiplications=1_000_000):
        dims=_matrix_dimensions(matrices)
        value,plan=self._call('execute_live_chain',matrices,objective=objective,max_live_entries=max_live_entries,max_multiplications=max_multiplications)
        return self._chain_result(value,plan,dims,True)

    def _chain_result(self,value,plan,dims,live):
        try:
            if _shape(value)!=(dims[0],dims[-1]):
                raise ValueError('invalid matrix result shape')
            p=self._decode_plan(plan,live)
            if p.dimensions!=dims:
                raise ValueError('invalid plan dimensions')
            return value,p
        except (ValueError,TypeError) as e:
            raise NativeWorkerError('invalid chain result') from e

    def matmul(self,a,b,*,max_multiplications=1_000_000):
        from .core import _shape
        am,ak=_shape(a);bk,bn=_shape(b)
        t=self.contract(Tensor((am,ak),(v for row in a for v in row)),
                        Tensor((bk,bn),(v for row in b for v in row)),[1],[0],
                        max_multiplications=max_multiplications)
        return [list(t.data[i*bn:(i+1)*bn]) for i in range(am)]


def _set_limits(mem,cpu,cap):
    import resource
    # Set hard limits before loading the native library or decoding the request.
    for kind,value in ((resource.RLIMIT_AS,mem),(resource.RLIMIT_CPU,cpu),
                       (resource.RLIMIT_FSIZE,cap),(resource.RLIMIT_CORE,0)):
        old=resource.getrlimit(kind)[1]
        value=min(value,old) if old!=resource.RLIM_INFINITY else value
        resource.setrlimit(kind,(value,value))


def _plan_wire(p):
    if type(p) is LiveChainPlan:
        return [p.dimensions,p.multiplications,p.peak_live_entries,p.schedule]
    if type(p) is ChainPlan:
        return [p.dimensions,p.multiplications,p.tree]
    raise TypeError('invalid plan type')


def _worker():
    library,mem,cpu,cap,candidates,states=sys.argv[1:]
    mem,cpu,cap=int(mem),int(cpu),int(cap)
    _set_limits(mem,cpu,cap)
    try:
        raw=sys.stdin.buffer.read(cap+1)
        if len(raw)>cap:
            raise ValueError('transfer limit')
        payload=json.loads(raw)
        engine=NativeEngine(library,max_output_bytes=cap,max_input_bytes=cap,
                            max_planner_candidates=int(candidates),max_planner_states=int(states))
        if type(payload) is dict:
            request=_unwire(payload)
            if set(request)!={'op','args','kwargs'} or request['op'] not in _OPERATIONS:
                raise ValueError('unsupported worker operation')
            op=request['op']
            if op=='contract_sparse':
                a,b,aa,ba=request['args']
                sparse=engine.contract_sparse(SparseTensor(*a),SparseTensor(*b),aa,ba,**request['kwargs'])
                result=[sparse.shape,sparse.entries]
            else:
                result=getattr(engine,op)(*request['args'],**request['kwargs'])
            if op in ('chain_plan','live_chain_plan'):
                result=_plan_wire(result)
            elif op in ('execute_chain','execute_live_chain'):
                result=[result[0],_plan_wire(result[1])]
            # Output bounds are allowed to exceed input coefficient size.
            # Oversized results are worker failures, not invalid input.
            try:
                response=['ok',_wire(result,cap)]
            except ValueError:
                response=['output_limit',None]
        else:
            a,b,aa,ba,work=payload
            def tensor(t):
                return Tensor(t[0],(Fraction(s) for s in t[1]))
            value=engine.contract(tensor(a),tensor(b),aa,ba,max_multiplications=work)
            response=['ok',[value.shape,[str(x) for x in value.data]]]
    except PlannerSearchLimit:
        response=['planner_limit',None]
    except NativeOutputLimit:
        response=['output_limit',None]
    except (ValueError,TypeError):
        response=['rejected',None]
    except OverflowError:
        response=['overflow',None]
    except ArithmeticError:
        response=['arithmetic',None]
    # Native aborts, MemoryError, signals and unexpected exceptions are failures.
    # The parent rejects any nonzero exit; no Python computational fallback.
    sys.stdout.write(json.dumps(response,separators=(',', ':'),allow_nan=False))
