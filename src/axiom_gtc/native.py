"""Explicit native C ABI interface. No silent Python computational fallback.

Load only a trusted locally built library. Python owns argument lifetimes;
C++ owns and frees the returned buffer. The reference Tensor is a value object.
"""
import ast
import sys
from array import array
import ctypes as C
from math import isfinite
from pathlib import Path
from fractions import Fraction
from .bounds import bounded_items, budget, exact, MAX_BITS, MAX_ENTRIES
from .binary_dot import BinaryDotOperand, CompactDotOperand
from .core import ChainPlan, _integer, _shape
from .tensor import Tensor
from .padic import OPERATIONS, _arguments
from .padic_ball import BALL_OPS, _exp, _op_args, _validate
from .sparse import SparseTensor, _contract_arguments
from .csr import CSRMatrixI64, I64_MAX, CSR_INDEX_BYTES, CSR_ENTRY_BYTES
from .live import PlannerSearchLimit, LiveChainPlan, MAX_LIVE_ENTRIES, _options, _matrix_dimensions


MAX_OUTPUT_BYTES = 64 * 1024**2
MAX_INPUT_BYTES = 64 * 1024**2
MAX_PLANNER_CANDIDATES = 2_000_000
MAX_PLANNER_STATES = 100_000


class NativeOutputLimit(ValueError):
    """The native serialized result exceeds the configured byte budget."""


class NativeInputLimit(ValueError):
    """The aggregate coefficient input exceeds its byte budget."""


class _InputEncoder:
    def __init__(self, cap):
        self.remaining = cap

    def array(self, values, count):
        # Every nonempty coefficient requires at least one byte and a NUL.
        if count > self.remaining // 2:
            raise NativeInputLimit('native bulk coefficient byte budget exceeded')
        result = (C.c_char_p * count)()
        for i, value in enumerate(values):
            data = str(value).encode('ascii')
            size = len(data) + 1
            if size > self.remaining:
                raise NativeInputLimit('native bulk coefficient byte budget exceeded')
            self.remaining -= size
            result[i] = data
        return result


class NativeEngine:
    def __init__(self, library, *, max_output_bytes=MAX_OUTPUT_BYTES,
                 max_input_bytes=MAX_INPUT_BYTES,
                 max_planner_candidates=MAX_PLANNER_CANDIDATES,
                 max_planner_states=MAX_PLANNER_STATES):
        self._max_planner_candidates = budget(max_planner_candidates, MAX_PLANNER_CANDIDATES)
        self._max_planner_states = budget(max_planner_states, MAX_PLANNER_STATES)
        if not self._max_planner_candidates or not self._max_planner_states:
            raise ValueError('planner budgets must be positive')
        self._max_input_bytes = budget(max_input_bytes, MAX_INPUT_BYTES)
        if not self._max_input_bytes:
            raise ValueError('input byte budget must be positive')
        self._max_output_bytes = budget(max_output_bytes, MAX_OUTPUT_BYTES)
        if not self._max_output_bytes:
            raise ValueError('output byte budget must be positive')
        self._lib = C.CDLL(str(Path(library).resolve(strict=True)))
        lib = self._lib
        lib.gtc_abi_version.argtypes = []
        lib.gtc_abi_version.restype = C.c_uint32
        if lib.gtc_abi_version() != 10:
            raise RuntimeError('unsupported AXIOM-GTC native ABI')
        lib.gtc_exchange_output_limit.argtypes = [C.c_size_t]
        lib.gtc_exchange_output_limit.restype = C.c_size_t
        lib.gtc_exchange_input_limit.argtypes = [C.c_size_t]
        lib.gtc_exchange_input_limit.restype = C.c_size_t
        for name in ('gtc_exchange_candidate_limit','gtc_exchange_state_limit'):
            fn = getattr(lib,name)
            fn.argtypes = [C.c_size_t]
            fn.restype = C.c_size_t
        self._projected_terms_i64 = getattr(lib, 'gtc_projected_terms_i64', None)
        if self._projected_terms_i64 is not None:
            i64s = C.POINTER(C.c_int64)
            self._projected_terms_i64.argtypes = [C.c_char_p, C.c_size_t, C.c_int,
                                                  i64s, C.c_size_t, i64s, C.c_size_t,
                                                  i64s, C.c_size_t]
            self._projected_terms_i64.restype = C.c_int
        self._mul_integer = getattr(lib, 'gtc_mul_integer', None)
        if self._mul_integer is not None:
            self._mul_integer.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
                                          C.c_size_t, C.c_void_p, C.c_size_t,
                                          C.POINTER(C.c_size_t)]
            self._mul_integer.restype = C.c_int
        self._mul_integer_limited = getattr(lib, 'gtc_mul_integer_limited', None)
        if self._mul_integer_limited is not None:
            self._mul_integer_limited.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
                C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
            self._mul_integer_limited.restype = C.c_int
        self._product_integers = getattr(lib, 'gtc_product_integers_limited', None)
        if self._product_integers is not None:
            self._product_integers.argtypes = [C.POINTER(C.c_char_p), C.POINTER(C.c_size_t),
                C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t,
                C.POINTER(C.c_size_t)]
            self._product_integers.restype = C.c_int
        self._product_integers_parallel = getattr(lib, 'gtc_product_integers_parallel_limited', None)
        if self._product_integers_parallel is not None:
            self._product_integers_parallel.argtypes = [C.POINTER(C.c_char_p), C.POINTER(C.c_size_t),
                C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t,
                C.POINTER(C.c_size_t)]
            self._product_integers_parallel.restype = C.c_int
        self._product_i64 = getattr(lib, 'gtc_product_i64_le_limited', None)
        if self._product_i64 is not None:
            self._product_i64.argtypes = [C.c_char_p, C.c_size_t, C.c_size_t, C.c_size_t,
                C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
            self._product_i64.restype = C.c_int
        self._product_packed = getattr(lib, 'gtc_product_packed_limited', None)
        if self._product_packed is not None:
            self._product_packed.argtypes = [C.c_char_p, C.c_size_t, C.c_size_t, C.c_size_t,
                C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
            self._product_packed.restype = C.c_int
        self._mul_integer_sparse = getattr(lib, 'gtc_mul_integer_sparse_limited', None)
        if self._mul_integer_sparse is not None:
            self._mul_integer_sparse.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
                C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
            self._mul_integer_sparse.restype = C.c_int
        self._mul_integer_signed_sparse = getattr(lib, 'gtc_mul_integer_signed_sparse_limited', None)
        if self._mul_integer_signed_sparse is not None:
            self._mul_integer_signed_sparse.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
                C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
            self._mul_integer_signed_sparse.restype = C.c_int
        self._mul_integer_convolution = getattr(lib, 'gtc_mul_integer_convolution_limited', None)
        if self._mul_integer_convolution is not None:
            self._mul_integer_convolution.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
                C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
            self._mul_integer_convolution.restype = C.c_int
        self._mul_signed_packed = getattr(lib, 'gtc_mul_signed_packed_limited', None)
        if self._mul_signed_packed is not None:
            self._mul_signed_packed.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
                C.c_size_t, C.c_size_t, C.c_size_t, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t)]
            self._mul_signed_packed.restype = C.c_int
        self._dot_binary = getattr(lib, 'gtc_dot_binary', None)
        if self._dot_binary is not None:
            self._dot_binary.argtypes = [C.c_char_p, C.c_size_t, C.c_size_t,
                                         C.c_char_p, C.c_size_t, C.c_size_t,
                                         C.c_size_t, C.c_uint64, C.c_void_p, C.c_size_t,
                                         C.POINTER(C.c_size_t)]
            self._dot_binary.restype = C.c_int
        self._dot_compact = getattr(lib, 'gtc_dot_compact', None)
        if self._dot_compact is not None:
            operand = [C.c_char_p, C.c_size_t, C.c_size_t, C.c_size_t]
            self._dot_compact.argtypes = operand*2 + [C.c_size_t, C.c_uint64, C.c_void_p,
                                                    C.c_size_t, C.POINTER(C.c_size_t)]
            self._dot_compact.restype = C.c_int
        dims = C.POINTER(C.c_size_t)
        values = C.POINTER(C.c_char_p)
        lib.gtc_contract.argtypes = [dims, C.c_size_t, values, C.c_size_t,
                                    dims, C.c_size_t, values, C.c_size_t,
                                    dims, dims, C.c_size_t, C.c_uint64,
                                    C.POINTER(C.c_void_p)]
        lib.gtc_contract.restype = C.c_int
        lib.gtc_free.argtypes = [C.c_void_p]
        lib.gtc_free.restype = None
        output = C.POINTER(C.c_void_p)
        functions = {
            'gtc_valuation': [C.c_char_p, C.c_uint32, C.POINTER(C.c_int64)],
            'gtc_padic_abs': [C.c_char_p, C.c_uint32, output],
            'gtc_crt': [values, values, C.c_size_t, output],
            'gtc_crt_recover': [values, values, C.c_size_t, C.c_char_p, C.c_char_p, output],
            'gtc_rational_reconstruct': [C.c_char_p,C.c_char_p,C.c_char_p,C.c_char_p,output],
            'gtc_finite_field_rank': [values,C.c_size_t,C.c_size_t,C.c_size_t,C.c_uint32,C.c_uint64,C.POINTER(C.c_size_t)],
            'gtc_padic_ball': [C.c_char_p,C.c_uint32,C.c_int32,output],
            'gtc_padic_ball_op': [C.c_uint32,C.c_int32,C.c_int32,C.c_char_p,C.c_int32,C.c_int32,C.c_char_p,C.c_int,output],
            'gtc_padic_ring': [C.c_char_p,C.c_char_p,C.c_uint32,C.c_uint32,C.c_int,output],
            'gtc_contract_sparse': [dims,C.c_size_t,dims,values,C.c_size_t,dims,C.c_size_t,dims,values,C.c_size_t,dims,dims,C.c_size_t,C.c_uint64,C.c_size_t,output],
            'gtc_smith_form': [values,C.c_size_t,C.c_size_t,C.c_size_t,C.c_uint64,output],
            'gtc_smith_invariants': [values,C.c_size_t,C.c_size_t,C.c_size_t,C.c_uint64,output],
            'gtc_dot_i64_batch': [C.POINTER(C.c_int64),C.POINTER(C.c_int64),C.c_size_t,C.c_size_t,C.c_uint64,output],
            'gtc_mean_width_bounds': [values,C.c_size_t,C.c_size_t,output],
            'gtc_planar_cost_interval': [values,C.c_size_t,C.c_uint64,C.c_uint32,output],
            'gtc_chain_plan': [dims,C.c_size_t,C.c_int,C.c_size_t,output],
            'gtc_chain_live_plan': [dims,C.c_size_t,C.c_int,C.c_size_t,output],
            'gtc_chain_execute': [dims,C.c_size_t,values,C.c_size_t,C.c_int,C.c_size_t,C.c_uint64,output],
        }
        # Additive capability; older ABI 10 libraries still work.
        self._csr = getattr(lib, 'gtc_csr_matmul_i64', None)
        if self._csr is not None:
            u32, i64 = C.POINTER(C.c_uint32), C.POINTER(C.c_int64)
            self._csr.argtypes = [
                C.c_size_t,C.c_size_t,C.c_size_t,u32,u32,i64,C.c_size_t,
                u32,u32,i64,C.c_size_t,C.c_uint64,C.c_size_t,u32,u32,i64,
                C.c_size_t,C.POINTER(C.c_size_t)]
            self._csr.restype = C.c_int
        for name, args in functions.items():
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = C.c_int

    def _run_projected_terms(self, terms, compact, left, right, outputs):
        """Return None if the optional signed-word path is inapplicable."""
        fn = self._projected_terms_i64
        if fn is None or not terms:
            return None
        if (len(left) + len(right))*8 > self._max_input_bytes or outputs*8 > self._max_output_bytes:
            return None
        try:
            a, b = array('q', left), array('q', right)
        except OverflowError:
            return None
        out = array('q', [0]) * outputs
        if a.itemsize != C.sizeof(C.c_int64):
            return None
        def buffer(values):
            return (C.c_int64 * len(values)).from_buffer(values)
        status = fn(terms, len(terms), compact, buffer(a), len(a), buffer(b), len(b),
                    buffer(out), outputs)
        if status in (4, 5, 6):
            return None
        if status:
            raise RuntimeError(f'native projected terms failed (status {status})')
        return tuple(out)

    @staticmethod
    def _check(status):
        if status == 1:
            raise ValueError('native input or resource budget rejected')
        if status == 3:
            raise PlannerSearchLimit('native joint planner search budget exceeded')
        if status == 4:
            raise NativeOutputLimit('native serialized output byte budget exceeded')
        if status == 5:
            raise NativeInputLimit('native coefficient input byte budget exceeded')
        if status != 0:
            raise RuntimeError('native computation failed')

    def _call(self, fn, *args):
        previous = self._lib.gtc_exchange_input_limit(self._max_input_bytes)
        if not previous:
            raise RuntimeError('native input budget configuration failed')
        try:
            candidates = self._lib.gtc_exchange_candidate_limit(self._max_planner_candidates)
            if not candidates:
                raise RuntimeError('native candidate budget configuration failed')
            try:
                states = self._lib.gtc_exchange_state_limit(self._max_planner_states)
                if not states:
                    raise RuntimeError('native state budget configuration failed')
                try:
                    self._check(fn(*args))
                finally:
                    self._lib.gtc_exchange_state_limit(states)
            finally:
                self._lib.gtc_exchange_candidate_limit(candidates)
        finally:
            self._lib.gtc_exchange_input_limit(previous)

    def _legacy_scalar_call(self,fn,*args):
        # Scalar operations never use the joint matrix planner.
        previous=self._lib.gtc_exchange_input_limit(self._max_input_bytes)
        if not previous:
            raise RuntimeError('native input budget configuration failed')
        try:
            self._check(fn(*args))
        finally:
            self._lib.gtc_exchange_input_limit(previous)

    def _result(self, fn, *args):
        out = C.c_void_p()
        previous = self._lib.gtc_exchange_output_limit(self._max_output_bytes)
        if not previous:
            raise RuntimeError('native output budget configuration failed')
        try:
            self._call(fn,*args,C.byref(out))
            if not out.value:
                raise RuntimeError('native output missing')
            return C.string_at(out).decode('ascii').splitlines()
        finally:
            try:
                if out.value:
                    self._lib.gtc_free(out)
            finally:
                self._lib.gtc_exchange_output_limit(previous)

    @staticmethod
    def _prime_arg(p):
        if not 2 <= _integer(p) <= 2**31-1:
            raise ValueError('invalid prime range')
        return p  # Primality is checked in C++.

    def _inputs(self):
        return _InputEncoder(self._max_input_bytes)

    def valuation(self, x, p):
        p = self._prime_arg(p)
        out = C.c_int64()
        self._call(self._lib.gtc_valuation,str(exact(x)).encode('ascii'),p,C.byref(out))
        return out.value

    def padic_abs(self, x, p):
        return Fraction(self._result(self._lib.gtc_padic_abs,str(exact(x)).encode('ascii'),self._prime_arg(p))[0])

    def padic_ring(self,a,p,precision,*,operation='reduce',b=None):
        a,b=_arguments(a,p,precision,operation,b)
        y=None if b is None else str(b).encode('ascii')
        return int(self._result(self._lib.gtc_padic_ring,str(a).encode('ascii'),y,p,precision,OPERATIONS.index(operation))[0])

    def padic_ball(self,x,p,precision):
        p=self._prime_arg(p)
        lines=self._result(self._lib.gtc_padic_ball,str(exact(x)).encode('ascii'),p,_exp(precision))
        return _validate((p,*map(int,lines)))

    def padic_ball_op(self,a,operation,b=None):
        a,b=_op_args(a,operation,b)
        p,v,n,u=a
        w,m,t=(0,0,None) if b is None else (b[1],b[2],str(b[3]).encode('ascii'))
        lines=self._result(self._lib.gtc_padic_ball_op,p,v,n,str(u).encode('ascii'),w,m,t,BALL_OPS.index(operation))
        return _validate((p,*map(int,lines)))

    def _crt_args(self, residues, moduli):
        a, m = bounded_items(residues,128), bounded_items(moduli,128)
        if not a or len(a)!=len(m):
            raise ValueError('require equal nonempty sequences')
        encoder = self._inputs()
        return encoder.array(map(_integer,a),len(a)),encoder.array(map(_integer,m),len(m)),len(a)

    def crt(self, residues, moduli):
        return tuple(map(int,self._result(self._lib.gtc_crt,*self._crt_args(residues,moduli))))

    def crt_recover(self, residues, moduli, lower, upper):
        lo, hi = str(_integer(lower)).encode('ascii'),str(_integer(upper)).encode('ascii')
        return int(self._result(self._lib.gtc_crt_recover,*self._crt_args(residues,moduli),lo,hi)[0])

    def rational_reconstruct(self, residue, modulus, numerator_bound, denominator_bound):
        args = tuple(str(_integer(x)).encode('ascii') for x in (residue,modulus,numerator_bound,denominator_bound))
        return Fraction(self._result(self._lib.gtc_rational_reconstruct,*args)[0])

    def finite_field_rank(self, matrix, p, *, max_operations=1_000_000):
        m,n = _shape(matrix)
        values = self._inputs().array((_integer(x) for row in matrix for x in row),m*n)
        out = C.c_size_t()
        self._call(self._lib.gtc_finite_field_rank,values,m*n,m,n,self._prime_arg(p),budget(max_operations),C.byref(out))
        return out.value

    def smith_invariants(self, matrix, *, max_minor_work=100_000):
        m,n = _shape(matrix)
        values = self._inputs().array((_integer(x) for row in matrix for x in row),m*n)
        return tuple(map(int,self._result(self._lib.gtc_smith_invariants,values,m*n,m,n,budget(max_minor_work))))

    def smith_form(self, matrix, *, max_operations=1_000_000):
        """Return immutable (D, U, V) with D=U*A*V and unimodular U,V."""
        m,n = _shape(matrix)
        if max(m,n)>32:
            raise ValueError('Smith dimension budget exceeded')
        values = self._inputs().array((_integer(x) for row in matrix for x in row),m*n)
        result = tuple(map(int,self._result(self._lib.gtc_smith_form,values,m*n,m,n,budget(max_operations))))
        if len(result)!=m*n+m*m+n*n:
            raise RuntimeError('invalid native Smith certificate size')
        def rows(start,r,c):
            return tuple(result[start+i*c:start+(i+1)*c] for i in range(r))
        return rows(0,m,n),rows(m*n,m,m),rows(m*n+m*m,n,n)

    def planar_cost_interval(self, points, d=2, *, precision=40):
        if not 1<=_integer(d)<2**64 or not 1<=_integer(precision)<=128:
            raise ValueError('invalid dimension or precision')
        pts = bounded_items(points,4096)
        if not pts:
            raise ValueError('require at least one site')
        def coordinates():
            for x,y in pts:
                for v in (x,y):
                    if type(v) not in (int,float,Fraction) or (type(v) is float and not isfinite(v)):
                        raise ValueError('require finite real coordinates')
                    yield exact(Fraction(v))
        coords=self._inputs().array(coordinates(),2*len(pts))
        rows=self._result(self._lib.gtc_planar_cost_interval,coords,len(pts),d,precision)
        def parse_hex(s):
            a,b=s.split('/')
            return Fraction(int(a,16),int(b,16))
        return tuple(map(parse_hex,rows))

    def prepare_integer(self, value, *, max_bits=2**21):
        """Own an immutable native GMP integer for repeated scalar products."""
        from .scalar import PreparedInteger
        return PreparedInteger(self,value,max_bits=max_bits)

    def multiply_prepared_integer(self, a, b, *, max_bits=2**21):
        """Multiply two live operands owned by this engine."""
        from .scalar import PreparedInteger
        if type(a) is not PreparedInteger or type(b) is not PreparedInteger:
            raise TypeError('prepared scalar operands required')
        if a._engine is not self or b._engine is not self:
            raise ValueError('prepared operands belong to a different engine')
        return a.multiply(b,max_bits=max_bits)

    def _validate_scalar(self,a,b,max_bits):
        if type(a) is not int or type(b) is not int:
            raise TypeError('scalar multiplication requires exact integers')
        if not budget(max_bits, 2**24):
            raise ValueError('scalar bit budget must be positive')
        ab,bb=a.bit_length(),b.bit_length()
        if max(ab,bb)>max_bits or (ab and bb and ab+bb-1>max_bits):
            raise ValueError('scalar bit budget exceeded')
        an,bn=1+(ab+7)//8,1+(bb+7)//8
        if an+bn>self._max_input_bytes:
            raise NativeInputLimit('native scalar input byte budget exceeded')
        lower=1+(ab+bb-1+7)//8 if ab and bb else 1
        if lower>self._max_output_bytes:
            raise NativeOutputLimit('native scalar output byte budget exceeded')
        return ab,bb,an,bn

    def sparse_arithmetic_workspace(self):
        """Own reusable compressed integer and sparse polynomial scratch."""
        from .sparse_arithmetic import SparseArithmeticWorkspace
        return SparseArithmeticWorkspace(self)

    def prepare_signed_terms(self,terms,*,negative=False):
        """Encode known non-adjacent signed digits without constructing an integer.

        Supply at most 16 (exponent, digit) pairs in increasing order,
        with gaps of at least two, digits +/-1, highest digit +1.
        The separate global sign applies to the positive magnitude.
        The empty sequence encodes zero and cannot be negative.
        """
        if type(negative) is not bool:
            raise TypeError('negative must be a bool')
        data=bytearray([negative])
        previous=-2
        last=1
        for i,(exponent,digit) in enumerate(terms):
            if i>=16:
                raise ValueError('signed term budget exceeded')
            budget(exponent,2**24)
            if type(digit) is not int:
                raise TypeError('signed digit must be an exact integer')
            if digit not in (-1,1) or exponent<previous+2:
                raise ValueError('require increasing non-adjacent signed digits')
            if len(data)+5>self._max_input_bytes:
                raise NativeInputLimit('native signed operand byte budget exceeded')
            data.extend(exponent.to_bytes(4,'little'))
            data.append(int(digit<0))
            previous=exponent
            last=digit
        if last<0 or (len(data)==1 and negative):
            raise ValueError('invalid signed magnitude')
        if len(data)>self._max_input_bytes:
            raise NativeInputLimit('native signed operand byte budget exceeded')
        return bytes(data)

    def multiply_signed_packed(self,a,b,*,max_bits=2**21):
        """Multiply compressed NAF operands, returning an exact Python integer.

        Native independently validates the format, exact operand widths,
        input and result limits. The output remains dense signed magnitude.
        Input budget counts compressed bytes, not hypothetical expansion.
        """
        if self._mul_signed_packed is None:
            raise NotImplementedError('native library lacks packed signed multiplier')
        if not budget(max_bits,2**24):
            raise ValueError('scalar bit budget must be positive')
        for raw in (a,b):
            if type(raw) is not bytes:
                raise TypeError('require immutable packed signed bytes')
            if not 1<=len(raw)<=81 or (len(raw)-1)%5:
                raise ValueError('invalid signed operand length')
        if len(a)+len(b)>self._max_input_bytes:
            raise NativeInputLimit('native signed operand byte budget exceeded')
        # For valid inputs the last exponent is the largest; malformed input
        # is rejected by native validation before publishing any result.
        upper=0 if len(a)==1 or len(b)==1 else (
            int.from_bytes(a[-5:-1],'little')+int.from_bytes(b[-5:-1],'little')+2)
        cap=min(self._max_output_bytes,1+(min(max_bits,upper)+7)//8)
        out,written=C.create_string_buffer(cap),C.c_size_t()
        self._check(self._mul_signed_packed(a,len(a),b,len(b),max_bits,
            self._max_input_bytes,self._max_output_bytes,out,cap,C.byref(written)))
        if not 1<=written.value<=cap:
            raise RuntimeError('invalid packed signed output size')
        raw=C.string_at(out,written.value)
        mag=int.from_bytes(raw[1:],'little')
        return -mag if raw[0] else mag

    def multiply_integer(self, a, b, *, max_bits=2**21, sparse=False, signed_sparse=False, convolution=False):
        """Exact native scalar product, with explicit input/result bit ceiling.

        Opt in to sparse set-bit or signed-run detection for large operands.
        The modes are mutually exclusive. Ordinary GMP remains the default;
        no retry on rejection. Tensor/dot coefficient bounds are unchanged.
        """
        if any(type(v) is not bool for v in (sparse,signed_sparse,convolution)):
            raise TypeError('scalar route flags must be bools')
        if sum((sparse,signed_sparse,convolution))>1:
            raise ValueError('choose one sparse scalar route')
        if convolution and self._mul_integer_convolution is None:
            raise NotImplementedError('native library lacks convolution scalar route')
        if signed_sparse and self._mul_integer_signed_sparse is None:
            raise NotImplementedError('native library lacks signed sparse scalar route')
        if sparse and self._mul_integer_sparse is None:
            raise NotImplementedError('native library lacks sparse scalar route')
        if self._mul_integer is None:
            raise NotImplementedError('native library does not support scalar multiplication')
        ab,bb,an,bn=self._validate_scalar(a,b,max_bits)
        def pack(value,width):
            return bytes((value<0,))+abs(value).to_bytes(width-1,'little')
        cap=min(self._max_output_bytes,1+(min(max_bits,ab+bb)+7)//8) if ab and bb else 1
        out,written=C.create_string_buffer(cap),C.c_size_t()
        pa=pack(a,an)
        limited=(self._mul_integer_convolution if convolution else
                 self._mul_integer_signed_sparse if signed_sparse else
                 self._mul_integer_sparse if sparse else self._mul_integer_limited)
        if limited is not None:
            pb=pa if a is b else pack(b,bn)
            self._check(limited(pa,an,pb,bn,max_bits,
                self._max_input_bytes,self._max_output_bytes,out,cap,C.byref(written)))
        else:
            pb=pack(b,bn)
            previous=self._lib.gtc_exchange_output_limit(self._max_output_bytes)
            if not previous:
                raise RuntimeError('native output budget configuration failed')
            try:
                self._legacy_scalar_call(self._mul_integer,pa,an,pb,bn,max_bits,
                                         out,cap,C.byref(written))
            finally:
                self._lib.gtc_exchange_output_limit(previous)
        if not 1<=written.value<=cap:
            raise RuntimeError('invalid native scalar output size')
        raw=C.string_at(out,written.value)
        mag=int.from_bytes(raw[1:],'little')
        return -mag if raw[0] else mag

    def multiply_integer_adaptive(self,a,b,*,python_max_bits,max_bits=2**21):
        """Opt-in, caller-selected Python/native crossover, with equal budgets.

        This is explicit dispatch, not a fallback from a rejected native call.
        No universal hardware-independent threshold is asserted.
        """
        if type(a) is not int or type(b) is not int:
            raise TypeError('scalar multiplication requires exact integers')
        budget(python_max_bits,2**24)
        if max(a.bit_length(),b.bit_length())>python_max_bits:
            return self.multiply_integer(a,b,max_bits=max_bits)
        self._validate_scalar(a,b,max_bits)
        result=a*b
        bits=result.bit_length()
        if bits>max_bits:
            raise ValueError('scalar bit budget exceeded')
        if 1+(bits+7)//8>self._max_output_bytes:
            raise NativeOutputLimit('native scalar output byte budget exceeded')
        return result

    def product_integers(self,values,*,max_bits=2**21,max_factors=MAX_ENTRIES,workers=1):
        """Exact bounded product using an adaptive product tree.

        Optional workers (1..4, including caller) cap per-call concurrency.
        The default remains single-threaded; small subtrees do not fork.

        Empty input returns one. All factors, including those after zero,
        are checked. Logical byte budgets charge encoded input and final
        output only, not the native tree's physical scratch allocation.
        """
        if self._product_integers is None:
            raise NotImplementedError('native library does not support product trees')
        if not budget(max_bits,2**24):
            raise ValueError('scalar bit budget must be positive')
        budget(max_factors,MAX_ENTRIES)
        if not budget(workers,4):
            raise ValueError('product worker budget must be positive')
        if workers!=1 and self._product_integers_parallel is None:
            raise NotImplementedError('native library does not support parallel product trees')
        factors=bounded_items(values,max_factors)
        sizes=[]
        remaining=self._max_input_bytes
        lower,upper=1,0
        zero=False
        for value in factors:
            if type(value) is not int:
                raise TypeError('scalar product requires exact integers')
            width=value.bit_length()
            if width>max_bits:
                raise ValueError('scalar bit budget exceeded')
            size=1+(width+7)//8
            if size>remaining:
                raise NativeInputLimit('native product input byte budget exceeded')
            remaining-=size
            sizes.append(size)
            if width:
                lower+=width-1
                upper+=width
            else:
                zero=True
        if not zero and lower>max_bits:
            raise ValueError('scalar bit budget exceeded')
        minimum=1 if zero else 1+(lower+7)//8
        if minimum>self._max_output_bytes:
            raise NativeOutputLimit('native product output byte budget exceeded')
        cap=1 if zero else min(self._max_output_bytes,1+(min(max_bits,max(1,upper))+7)//8)
        packed=[bytes((v<0,))+abs(v).to_bytes(s-1,'little') for v,s in zip(factors,sizes)]
        n=len(factors)
        data=(C.c_char_p*n)(*packed)
        lengths=(C.c_size_t*n)(*sizes)
        out,written=C.create_string_buffer(cap),C.c_size_t()
        if workers==1:
            self._check(self._product_integers(data,lengths,n,max_bits,self._max_input_bytes,
                self._max_output_bytes,out,cap,C.byref(written)))
        else:
            self._check(self._product_integers_parallel(data,lengths,n,max_bits,self._max_input_bytes,
                self._max_output_bytes,workers,out,cap,C.byref(written)))
        if not 1<=written.value<=cap:
            raise RuntimeError('invalid native product output size')
        raw=C.string_at(out,written.value)
        mag=int.from_bytes(raw[1:],'little')
        return -mag if raw[0] else mag

    def prepare_product_i64(self,values,*,max_factors=MAX_ENTRIES):
        """Create reusable immutable LE int64 bytes from an array or exact ints.

        The signed fixed-width format charges eight bytes per factor.
        No native handles or mutable buffers are retained.
        """
        budget(max_factors,MAX_ENTRIES)
        if type(values) is array:
            if values.typecode!='q' or values.itemsize!=8:
                raise TypeError('require signed 64-bit array (typecode q)')
            if len(values)>max_factors:
                raise ValueError('product factor budget exceeded')
            if len(values)>self._max_input_bytes//8:
                raise NativeInputLimit('native packed product input byte budget exceeded')
            words=values if sys.byteorder=='little' else values[:]
        else:
            words=array('q')
            if words.itemsize!=8:
                raise RuntimeError('signed 64-bit array unavailable')
            for i,value in enumerate(values):
                if i>=max_factors:
                    raise ValueError('product factor budget exceeded')
                if i>=self._max_input_bytes//8:
                    raise NativeInputLimit('native packed product input byte budget exceeded')
                if type(value) is not int:
                    raise TypeError('packed product requires exact integers')
                if not -(1<<63)<=value<(1<<63):
                    raise ValueError('packed product factor outside signed 64-bit range')
                words.append(value)
        if sys.byteorder!='little':
            words.byteswap()
        return words.tobytes()

    def product_i64_workspace(self,*,max_bits=2**21,max_factors=MAX_ENTRIES):
        """Own reusable single-worker native and output scratch for int64 products."""
        from .scalar import IntegerProductWorkspace
        return IntegerProductWorkspace(self,max_bits=max_bits,max_factors=max_factors)

    def product_i64(self,values,*,max_bits=2**21,max_factors=MAX_ENTRIES):
        """Exact product of int64 factors; bytes are reusable packed LE input.

        Accepts immutable packed bytes, array('q'), or an iterable of exact
        signed int64 integers. Input budget counts actual fixed-width bytes.
        This explicit, single-worker route does not change general products.
        """
        if self._product_i64 is None:
            raise NotImplementedError('native library does not support packed int64 products')
        if not budget(max_bits,2**24):
            raise ValueError('scalar bit budget must be positive')
        budget(max_factors,MAX_ENTRIES)
        raw=values if type(values) is bytes else self.prepare_product_i64(values,max_factors=max_factors)
        if len(raw)%8 or len(raw)//8>max_factors:
            raise ValueError('packed product length or factor budget exceeded')
        if len(raw)>self._max_input_bytes:
            raise NativeInputLimit('native packed product input byte budget exceeded')
        n=len(raw)//8
        cap=min(self._max_output_bytes,1+(min(max_bits,max(1,64*n))+7)//8)
        out,written=C.create_string_buffer(cap),C.c_size_t()
        self._check(self._product_i64(raw,len(raw),n,max_bits,self._max_input_bytes,
            self._max_output_bytes,out,cap,C.byref(written)))
        if not 1<=written.value<=cap:
            raise RuntimeError('invalid native packed product output size')
        result=C.string_at(out,written.value)
        mag=int.from_bytes(result[1:],'little')
        return -mag if result[0] else mag

    def prepare_product_packed(self,values,*,max_factors=MAX_ENTRIES):
        """Prepare immutable contiguous arbitrary-width factor records.

        Counts length headers toward input bytes; factor widths are bounded
        by the scalar ceiling. Actual execution may impose smaller limits.
        """
        from .scalar import PackedIntegerProduct
        budget(max_factors,MAX_ENTRIES)
        data=bytearray()
        count=0
        for value in values:
            if count>=max_factors:
                raise ValueError('product factor budget exceeded')
            if type(value) is not int:
                raise TypeError('packed product requires exact integers')
            width=value.bit_length()
            if width>2**24:
                raise ValueError('scalar bit budget exceeded')
            size=1+(width+7)//8
            if len(data)+4+size>self._max_input_bytes:
                raise NativeInputLimit('native packed product input byte budget exceeded')
            data.extend(size.to_bytes(4,'little'))
            data.append(int(value<0))
            data.extend(abs(value).to_bytes(size-1,'little'))
            count+=1
        return PackedIntegerProduct(bytes(data),count)

    def prepare_product_powers(self,pairs,*,max_factors=MAX_ENTRIES):
        """Prepare (exact integer, positive multiplicity) records without expansion.

        max_factors bounds the sum of multiplicities; input bytes count the
        actual compressed records, including both four-byte headers.
        """
        from .scalar import PackedPowerProduct
        budget(max_factors,MAX_ENTRIES)
        data=bytearray()
        expanded=count=0
        for value,exponent in pairs:
            if type(value) is not int:
                raise TypeError('power product requires exact integer bases')
            if not budget(exponent,max_factors-expanded):
                raise ValueError('power product multiplicity must be positive')
            width=value.bit_length()
            if width>2**24:
                raise ValueError('scalar bit budget exceeded')
            size=1+(width+7)//8
            if len(data)+8+size>self._max_input_bytes:
                raise NativeInputLimit('native power product input byte budget exceeded')
            data.extend(size.to_bytes(4,'little'))
            data.extend(exponent.to_bytes(4,'little'))
            data.append(int(value<0))
            data.extend(abs(value).to_bytes(size-1,'little'))
            expanded+=exponent
            count+=1
        return PackedPowerProduct(bytes(data),count)

    def product_packed_workspace(self,*,max_bits=2**21,max_factors=MAX_ENTRIES):
        """Own reusable single-worker scratch for framed arbitrary-width products."""
        from .scalar import WideIntegerProductWorkspace
        return WideIntegerProductWorkspace(self,max_bits=max_bits,max_factors=max_factors)

    def product_packed(self,packed,*,max_bits=2**21,max_factors=MAX_ENTRIES,workers=1):
        """Evaluate reusable packed factors; no per-factor ctypes objects.

        The format charges all record headers against input bytes. Native
        validates the framing, signs, values and exact result on every call.
        """
        from .scalar import PackedIntegerProduct
        if self._product_packed is None:
            raise NotImplementedError('native library does not support framed products')
        if type(packed) is not PackedIntegerProduct:
            raise TypeError('require a PackedIntegerProduct')
        if not budget(max_bits,2**24) or not budget(workers,4):
            raise ValueError('scalar bit and worker budgets must be positive')
        if packed.count>budget(max_factors,MAX_ENTRIES):
            raise ValueError('product factor budget exceeded')
        raw=packed.payload
        if len(raw)>self._max_input_bytes:
            raise NativeInputLimit('native packed product input byte budget exceeded')
        # All framing and sign bytes are excluded from this upper bound.
        upper=max(1,8*(len(raw)-5*packed.count))
        cap=min(self._max_output_bytes,1+(min(max_bits,upper)+7)//8)
        out,written=C.create_string_buffer(cap),C.c_size_t()
        self._check(self._product_packed(raw,len(raw),packed.count,max_bits,
            self._max_input_bytes,self._max_output_bytes,workers,out,cap,C.byref(written)))
        if not 1<=written.value<=cap:
            raise RuntimeError('invalid native packed product output size')
        result=C.string_at(out,written.value)
        mag=int.from_bytes(result[1:],'little')
        return -mag if result[0] else mag

    def dot_binary(self, a, b, *, max_multiplications=1_000_000):
        """Exact opt-in dot for two reusable prepared binary integer operands.

        Tested separately from the original integer_dot route. No automatic
        dispatch or fallback. Work, packed input, and binary output ceilings
        apply; the certified coefficient bound is the same as the direct dot.
        """
        return self._run_packed_dot(self._dot_binary, BinaryDotOperand, a, b, max_multiplications)

    def dot_compact(self, a, b, *, max_multiplications=1_000_000):
        """Exact opt-in dot for two variable-width or sparse prepared operands."""
        return self._run_packed_dot(self._dot_compact, CompactDotOperand, a, b, max_multiplications)

    def _run_packed_dot(self, fn, operand_type, a, b, max_multiplications):
        if fn is None:
            raise NotImplementedError('native library does not support requested packed dot')
        if type(a) is not operand_type or type(b) is not operand_type:
            raise TypeError('packed dot requires matching prepared operands')
        work = budget(max_multiplications)
        if a.count != b.count or a.count > work:
            raise ValueError('binary dot count or work budget exceeded')
        if a.packed_payload_bytes + b.packed_payload_bytes > self._max_input_bytes:
            raise NativeInputLimit('native binary dot input byte budget exceeded')
        cap = min(self._max_output_bytes, 1+(MAX_BITS+7)//8)
        out, written = C.create_string_buffer(cap), C.c_size_t()
        def args(v):
            fields = (v._payload, v.packed_payload_bytes, v.width)
            return (*fields, v.nonzeros) if operand_type is CompactDotOperand else fields
        self._call(fn, *args(a), *args(b), a.count, work, out, cap, C.byref(written))
        raw = C.string_at(out, written.value)
        mag = int.from_bytes(raw[1:], 'little')
        return -mag if raw[0] else mag

    def dot_i64_batch(self,a,b,width,*,max_multiplications=1_000_000):
        """Zero-copy writable native-endian signed 64-bit input; decimal output.

        The caller must not resize or mutate either buffer during the call.
        Read-only, strided and differently typed buffers are rejected.
        """
        if not 1<=_integer(width)<=MAX_ENTRIES:
            raise ValueError('invalid batch width')
        work=budget(max_multiplications)
        av,bv=memoryview(a),memoryview(b)
        for v in (av,bv):
            if v.ndim!=1 or v.format!='q' or v.itemsize!=8 or v.readonly or not v.c_contiguous:
                raise ValueError('require contiguous writable signed int64 buffer (format q)')
        n=len(av)
        if not n or n!=len(bv) or n%width or n>MAX_ENTRIES or n>work:
            raise ValueError('invalid batch dimensions or work budget')
        if av.nbytes+bv.nbytes>self._max_input_bytes:
            raise NativeInputLimit('native binary input byte budget exceeded')
        ptr=C.c_int64*n
        ap,bp=ptr.from_buffer(av),ptr.from_buffer(bv)
        if C.addressof(ap)%C.alignment(C.c_int64) or C.addressof(bp)%C.alignment(C.c_int64):
            raise ValueError('require naturally aligned signed int64 buffers')
        rows=self._result(self._lib.gtc_dot_i64_batch,ap,bp,n//width,width,work)
        if len(rows)!=n//width:
            raise RuntimeError('invalid native batch result size')
        return tuple(map(int,rows))

    def mean_width_bounds(self, points):
        pts = [tuple(bounded_items(p,16)) for p in bounded_items(points,4096)]
        if not pts or not pts[0] or any(len(p)!=len(pts[0]) for p in pts):
            raise ValueError('invalid site dimensions')
        dim=len(pts[0])
        coords=self._inputs().array((exact(x) for row in pts for x in row),len(pts)*dim)
        rows=self._result(self._lib.gtc_mean_width_bounds,coords,len(pts),dim)
        return tuple(Fraction(int(a,16),int(b,16)) for a,b in (s.split('/') for s in rows))

    def planar_shared_bit_cost(self,points,d=2):
        lo,hi=self.planar_cost_interval(points,d)
        if hi and (not lo or hi-lo>lo/Fraction(10**9)):
            raise ArithmeticError('float cost not certified to relative tolerance; use interval API')
        result=float((lo+hi)/2)
        if not isfinite(result) or (result==0 and lo>0):
            raise OverflowError('geometric cost not representable')
        return result

    def chain_plan(self, dimensions, *, max_intermediate_entries=None):
        d = tuple(bounded_items(dimensions,129))
        if not 2<=len(d)<=129 or any(not 0<_integer(x)<=MAX_ENTRIES for x in d):
            raise ValueError('invalid chain dimensions')
        constrained = max_intermediate_entries is not None
        cap = budget(max_intermediate_entries,MAX_ENTRIES) if constrained else 0
        cost,tree = self._result(self._lib.gtc_chain_plan,(C.c_size_t*len(d))(*d),len(d),int(constrained),cap)
        return ChainPlan(d,int(cost),ast.literal_eval(tree))

    @staticmethod
    def _live_result(d, rows):
        return LiveChainPlan(d,int(rows[0]),int(rows[1]),ast.literal_eval(rows[2]))

    def live_chain_plan(self, dimensions, *, objective='joint', max_live_entries=MAX_LIVE_ENTRIES):
        d,mode,cap,_ = _options(dimensions,objective,max_live_entries)
        rows=self._result(self._lib.gtc_chain_live_plan,(C.c_size_t*len(d))(*d),len(d),mode,cap)
        return self._live_result(d,rows)

    def execute_live_chain(self, matrices, *, objective='joint', max_live_entries=MAX_LIVE_ENTRIES,
                           max_multiplications=1_000_000):
        d,mode,cap,count = _options(_matrix_dimensions(matrices),objective,max_live_entries)
        work=budget(max_multiplications)
        values=self._inputs().array((x for m in matrices for row in m for x in row),count)
        rows=self._result(self._lib.gtc_chain_execute,(C.c_size_t*len(d))(*d),len(d),values,count,mode,cap,work)
        plan=self._live_result(d,rows)
        values=tuple(map(Fraction,rows[3:]))
        if len(values)!=d[0]*d[-1]:
            raise RuntimeError('invalid native chain result size')
        return [list(values[i*d[-1]:(i+1)*d[-1]]) for i in range(d[0])],plan

    def execute_chain(self, matrices, *, max_multiplications=1_000_000):
        result,plan=self.execute_live_chain(matrices,objective='work',max_multiplications=max_multiplications)
        return result,ChainPlan(plan.dimensions,plan.multiplications,plan.tree)

    def contract(self, a, b, axes_a, axes_b, *, max_multiplications=1_000_000):
        if type(a) is not Tensor or type(b) is not Tensor:
            raise TypeError('Tensor operands required')
        aa = tuple(bounded_items(axes_a, len(a.shape)))
        ab = tuple(bounded_items(axes_b, len(b.shape)))
        for axes, shape in ((aa,a.shape),(ab,b.shape)):
            if any(type(i) is not int or not 0 <= i < len(shape) for i in axes) or len(set(axes)) != len(axes):
                raise ValueError('invalid contraction axes')
        if tuple(a.shape[i] for i in aa) != tuple(b.shape[i] for i in ab):
            raise ValueError('incompatible contraction axes')
        work = budget(max_multiplications)
        def dims(seq):
            return (C.c_size_t * len(seq))(*seq)
        encoder = self._inputs()
        def values(t):
            return encoder.array(t.data,len(t.data))
        rows = self._result(self._lib.gtc_contract,dims(a.shape),len(a.shape),values(a),len(a.data),
                            dims(b.shape),len(b.shape),values(b),len(b.data),dims(aa),dims(ab),len(aa),work)
        shape = tuple(n for i,n in enumerate(a.shape) if i not in aa) + tuple(n for i,n in enumerate(b.shape) if i not in ab)
        return Tensor(shape,(Fraction(s) for s in rows))

    def prepare_projected_csr_chain_i64(self,matrices,*,max_multiplications=1_000_000):
        """Own a chain with fixed projected endpoints; omitted input rows are zero."""
        from .csr_chain_plan import CSRChainPlanI64
        return CSRChainPlanI64(self,matrices,max_multiplications=max_multiplications,projected=True)

    def prepare_csr_chain_i64(self,matrices,*,max_multiplications=1_000_000):
        """Own an immutable numeric CSR chain for repeated vector actions."""
        from .csr_chain_plan import CSRChainPlanI64
        return CSRChainPlanI64(self,matrices,max_multiplications=max_multiplications)

    def prepare_csr_chain_buffers_i64(self,matrices,*,max_multiplications=1_000_000,projected=False):
        """Prepare immutable chain directly from typed canonical CSR descriptors.

        Each item is (shape, row_offsets, columns, signed_int64_values).
        Offsets/columns use native signed or unsigned 32-bit 1-D buffers; values
        use native signed 64-bit 1-D buffers. Native creation independently
        validates all CSR offsets/order/range/nonzero and arithmetic contracts,
        then owns a snapshot. Writable buffers are borrowed for this operation,
        read-only buffers copied. No concurrent mutation during creation.
        """
        from .csr_chain_plan import CSRChainPlanI64
        return CSRChainPlanI64(self,matrices,max_multiplications=max_multiplications,projected=projected,buffers=True)

    def csr_chain_apply_i64(self,matrices,vector,*,max_multiplications=1_000_000):
        """Apply a right-associated CSR chain to a dense exact int64 vector."""
        from .csr_chain import chain_apply
        return chain_apply(self,matrices,vector,max_multiplications=max_multiplications)

    def prepare_csr_i64(self,a,b,*,max_multiplications=1_000_000,max_output_entries=MAX_ENTRIES):
        """Create a reusable exact integer CSR plan with a fixed pattern."""
        from .csr_plan import CSRPlanI64
        return CSRPlanI64(self,a,b,max_multiplications=max_multiplications,
                          max_output_entries=max_output_entries)

    def csr_matmul_i64(self,a,b,*,max_multiplications=1_000_000,max_output_entries=MAX_ENTRIES):
        """Exact binary CSR product. Explicit API rejects uncertified bounds."""
        if self._csr is None:
            raise NotImplementedError('native library lacks the optional CSR extension')
        if type(a) is not CSRMatrixI64 or type(b) is not CSRMatrixI64 or a.shape[1]!=b.shape[0]:
            raise ValueError('compatible CSRMatrixI64 operands required')
        m,k=a.shape
        n=b.shape[1]
        work,cap=budget(max_multiplications),budget(max_output_entries,MAX_ENTRIES)
        for x in (a,b):
            if (not all(type(d) is int and 1<=d<=MAX_ENTRIES for d in x.shape)
                    or len(x._rows)!=x.shape[0]+1 or len(x._cols)!=x.nnz or x.nnz>MAX_ENTRIES):
                raise ValueError('invalid CSR buffer lengths')
        # Always check, including operands returned by earlier native calls
        # (their bound is computed once on first use), so an uncertified
        # product fails with this message rather than a generic native status.
        if k*a._magnitude()*b._magnitude()>I64_MAX:
            raise ValueError('integer accumulation bound not certified')
        if a.nbytes+b.nbytes>self._max_input_bytes:
            raise NativeInputLimit('native binary CSR input byte budget exceeded')
        row_bytes=CSR_INDEX_BYTES*(m+1)
        if row_bytes>self._max_output_bytes:
            raise NativeOutputLimit('native binary CSR output byte budget exceeded')
        capacity=min(cap,m*n,(self._max_output_bytes-row_bytes)//CSR_ENTRY_BYTES)
        rows=array('I',[0])*(m+1)
        cols=array('I',[0])*capacity
        values=array('q',[0])*capacity
        def ptr(buf,typ): return (typ*len(buf)).from_buffer(buf) if buf else None
        def args(x): return (ptr(x._rows,C.c_uint32),ptr(x._cols,C.c_uint32),ptr(x._values,C.c_int64),x.nnz)
        count=C.c_size_t()
        previous=self._lib.gtc_exchange_output_limit(self._max_output_bytes)
        if not previous: raise RuntimeError('native output budget configuration failed')
        # ctypes views export the output arrays' buffers. Hold them by name and
        # release them explicitly: the arrays are resized below, which fails
        # (BufferError) while any export is alive.
        outputs=(ptr(rows,C.c_uint32),ptr(cols,C.c_uint32),ptr(values,C.c_int64))
        try:
            self._call(self._csr,m,k,n,*args(a),*args(b),work,cap,*outputs,capacity,C.byref(count))
        finally:
            self._lib.gtc_exchange_output_limit(previous)
            del outputs
        if count.value>capacity or rows[-1]!=count.value:
            raise RuntimeError('invalid native CSR result size')
        del cols[count.value:]
        del values[count.value:]
        return CSRMatrixI64._from_buffers((m,n),rows,cols,values)

    def contract_sparse(self,a,b,axes_a,axes_b,*,max_multiplications=1_000_000,max_output_entries=MAX_ENTRIES):
        """Exact sparse contraction; the result never depends on the kernel used.

        Kernel selection depends on the engine's byte budgets. With the
        default max_input_bytes and max_output_bytes, a rank-two A[1]xB[0]
        product of int64 integers within the certified accumulation bound
        runs on the binary CSR kernel, whose budgets count binary CSR bytes
        (4-byte indices, 8-byte values). With any custom byte budget, every
        contraction uses the general GMP kernel, whose budgets count decimal
        text bytes. A custom budget therefore keeps its documented text
        meaning, but it is not comparable with the default case, and the same
        call may take a different kernel (with different speed) once a budget
        is changed. Multiplication and output-entry limits mean the same in
        both kernels.
        """
        aa,ba,_,_,shape,work,cap=_contract_arguments(a,b,axes_a,axes_b,max_multiplications,max_output_entries)
        # Preserve text-budget semantics for callers with custom byte caps.
        # Default caps dominate all possible bounded int64 text/CSR payloads.
        if (self._csr is not None and len(a.shape)==len(b.shape)==2 and aa==(1,) and ba==(0,)
                and self._max_input_bytes==MAX_INPUT_BYTES and self._max_output_bytes==MAX_OUTPUT_BYTES):
            # The conversion validates coefficients and computes bounds in
            # one pass. Only conversion rejection can select the GMP path;
            # never retry a failed native computation silently.
            try:
                ca,cb=CSRMatrixI64.from_sparse(a),CSRMatrixI64.from_sparse(b)
            except ValueError:
                pass
            else:
                if a.shape[1]*ca._max_abs*cb._max_abs<=I64_MAX:
                    return self.csr_matmul_i64(ca,cb,max_multiplications=work,max_output_entries=cap).to_sparse()
        def dims(seq): return (C.c_size_t*len(seq))(*seq)
        encoder = self._inputs()
        def args(t):
            val=encoder.array((x for _,x in t.entries),len(t.entries))
            ix=tuple(i for key,_ in t.entries for i in key)
            return dims(t.shape),len(t.shape),dims(ix),val,len(t.entries)
        rows=self._result(self._lib.gtc_contract_sparse,*args(a),*args(b),dims(aa),dims(ba),len(aa),work,cap)
        if len(rows)%2 or len(rows)//2>cap: raise RuntimeError('invalid sparse native result')
        if len(shape)==2:
            return SparseTensor._from_native_rank2(shape,rows)
        return SparseTensor(shape,((tuple(map(int,rows[i].split(','))) if rows[i] else (),
                                   Fraction(rows[i+1]) if '/' in rows[i+1] else int(rows[i+1]))
                                  for i in range(0,len(rows),2)))

    def matmul(self,a,b,*,max_multiplications=1_000_000):
        from .core import _shape
        am,ak=_shape(a); bk,bn=_shape(b)
        t=self.contract(Tensor((am,ak),(v for row in a for v in row)),
                        Tensor((bk,bn),(v for row in b for v in row)),[1],[0],
                        max_multiplications=max_multiplications)
        return [list(t.data[i*bn:(i+1)*bn]) for i in range(am)]
