"""Immutable native GMP handles for opt-in repeated integer multiplication."""
import ctypes as C
from dataclasses import dataclass
from threading import RLock
from weakref import finalize

from .bounds import budget, MAX_ENTRIES
from .native import NativeInputLimit, NativeOutputLimit


class PreparedInteger:
    """An owned GMP integer. Close explicitly or use a context manager.

    Creation copies its input. Handle memory is not a physical RAM budget;
    callers control the number of retained handles. Execution charges both
    logical input sizes even for repeated operands.
    """

    def __init__(self, engine, value, *, max_bits=2**21):
        if type(value) is not int:
            raise TypeError('prepared scalar requires an exact integer')
        bits=value.bit_length()
        if not budget(max_bits,2**24) or bits>max_bits:
            raise ValueError('scalar bit budget exceeded')
        size=1+(bits+7)//8
        if size>engine._max_input_bytes:
            raise NativeInputLimit('native scalar input byte budget exceeded')
        lib=engine._lib
        try:
            create=lib.gtc_integer_prepare
            execute=lib.gtc_mul_prepared_integer
            free=lib.gtc_integer_free
        except AttributeError as exc:
            raise NotImplementedError('native library lacks prepared scalar extension') from exc
        create.argtypes=[C.c_char_p,C.c_size_t,C.c_size_t,C.POINTER(C.c_void_p)]
        create.restype=C.c_int
        execute.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t,C.POINTER(C.c_size_t)]
        execute.restype=C.c_int
        free.argtypes=[C.c_void_p];free.restype=None
        create_limited=getattr(lib,'gtc_integer_prepare_limited',None)
        execute_limited=getattr(lib,'gtc_mul_prepared_integer_limited',None)
        if create_limited is not None:
            create_limited.argtypes=[C.c_char_p,C.c_size_t,C.c_size_t,C.c_size_t,C.POINTER(C.c_void_p)]
            create_limited.restype=C.c_int
        if execute_limited is not None:
            execute_limited.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_size_t,C.c_size_t,
                                      C.c_void_p,C.c_size_t,C.POINTER(C.c_size_t)]
            execute_limited.restype=C.c_int
        self._execute_limited=execute_limited
        raw=bytes((value<0,))+abs(value).to_bytes(size-1,'little')
        handle=C.c_void_p()
        self._engine=engine;self._execute=execute;self._lock=RLock()
        self._bits=bits;self._bytes=size
        try:
            if create_limited is not None:
                engine._check(create_limited(raw,size,max_bits,engine._max_input_bytes,C.byref(handle)))
            else:
                engine._legacy_scalar_call(create,raw,size,max_bits,C.byref(handle))
            if not handle.value:
                raise RuntimeError('invalid prepared scalar handle')
            self._handle=handle
            self._finalizer=finalize(self,free,handle)
        except BaseException:
            if handle.value:free(handle)
            raise

    @property
    def bit_length(self):
        return self._bits

    def close(self):
        with self._lock:self._finalizer()

    def __enter__(self):
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('prepared scalar is closed')
        return self

    def __exit__(self,*exc):
        self.close()

    def __reduce_ex__(self,protocol):
        raise TypeError('prepared scalars cannot be copied or serialized')

    def multiply(self,other,*,max_bits=2**21):
        if type(other) is not PreparedInteger or other._engine is not self._engine:
            raise ValueError('prepared scalars must belong to the same engine')
        if not budget(max_bits,2**24):
            raise ValueError('scalar bit budget must be positive')
        # Deterministic lock order prevents A*B versus B*A deadlocks.
        first,second=sorted((self,other),key=id)
        with first._lock,second._lock:
            if not self._finalizer.alive or not other._finalizer.alive:
                raise ValueError('prepared scalar is closed')
            ab,bb=self._bits,other._bits
            if max(ab,bb)>max_bits or (ab and bb and ab+bb-1>max_bits):
                raise ValueError('scalar bit budget exceeded')
            engine=self._engine
            if self._bytes+other._bytes>engine._max_input_bytes:
                raise NativeInputLimit('native scalar input byte budget exceeded')
            lower=1+(ab+bb-1+7)//8 if ab and bb else 1
            if lower>engine._max_output_bytes:
                raise NativeOutputLimit('native scalar output byte budget exceeded')
            cap=min(engine._max_output_bytes,1+(min(max_bits,ab+bb)+7)//8) if ab and bb else 1
            out,written=C.create_string_buffer(cap),C.c_size_t()
            if self._execute_limited is not None:
                engine._check(self._execute_limited(self._handle,other._handle,max_bits,
                    engine._max_input_bytes,engine._max_output_bytes,out,cap,C.byref(written)))
            else:
                previous=engine._lib.gtc_exchange_output_limit(engine._max_output_bytes)
                if not previous:raise RuntimeError('native output budget configuration failed')
                try:
                    engine._legacy_scalar_call(self._execute,self._handle,other._handle,max_bits,
                                               out,cap,C.byref(written))
                finally:
                    engine._lib.gtc_exchange_output_limit(previous)
            if not 1<=written.value<=cap:
                raise RuntimeError('invalid prepared scalar result size')
            raw=C.string_at(out,written.value)
            mag=int.from_bytes(raw[1:],'little')
            return -mag if raw[0] else mag


@dataclass(frozen=True)
class PackedIntegerProduct:
    """Immutable length-framed scalar records; native revalidates every call."""
    payload: bytes
    count: int

    def __post_init__(self):
        budget(self.count,MAX_ENTRIES)
        if type(self.payload) is not bytes:
            raise TypeError('packed product payload must be immutable bytes')
        if len(self.payload)>64*1024**2:
            raise ValueError('packed product exceeds format byte ceiling')
        if (self.count==0 and self.payload) or self.count>len(self.payload)//5:
            raise ValueError('packed product count or length mismatch')


class IntegerProductWorkspace:
    """Reusable scratch for different packed int64 products, not a result cache.

    Use a context manager or close explicitly. Python serializes execution
    and close. Scratch retains capacity up to the largest attempted product
    until close; logical count/bit ceilings are not physical memory quotas.
    Do not use for secrets requiring memory erasure.
    """

    def __init__(self,engine,*,max_bits=2**21,max_factors=MAX_ENTRIES):
        if not budget(max_bits,2**24):
            raise ValueError('scalar bit budget must be positive')
        budget(max_factors,MAX_ENTRIES)
        lib=engine._lib
        try:
            create=lib.gtc_product_i64_workspace_create
            execute=lib.gtc_product_i64_workspace_execute
            free=lib.gtc_product_i64_workspace_free
        except AttributeError as exc:
            raise NotImplementedError('native library lacks packed product workspace') from exc
        size=C.c_size_t
        create.argtypes=[size,size,C.POINTER(C.c_void_p)]
        create.restype=C.c_int
        execute.argtypes=[C.c_void_p,C.c_char_p,size,size,size,size,size,
                          C.c_void_p,size,C.POINTER(size)]
        execute.restype=C.c_int
        free.argtypes=[C.c_void_p];free.restype=None
        self._engine=engine;self._execute=execute;self._lock=RLock()
        self._max_bits=max_bits;self._max_factors=max_factors
        self._out=None;self._written=size()
        handle=C.c_void_p()
        try:
            engine._check(create(max_factors,max_bits,C.byref(handle)))
            if not handle.value:
                raise RuntimeError('invalid product workspace handle')
            self._handle=handle
            self._finalizer=finalize(self,free,handle)
        except BaseException:
            if handle.value:free(handle)
            raise

    def close(self):
        with self._lock:
            self._finalizer()
            self._out=None

    def __enter__(self):
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('product workspace is closed')
        return self

    def __exit__(self,*exc):
        self.close()

    def __reduce_ex__(self,protocol):
        raise TypeError('product workspaces cannot be copied or serialized')

    def product(self,values,*,max_bits=None):
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('product workspace is closed')
            if max_bits is None:
                max_bits=self._max_bits
            if not budget(max_bits,self._max_bits):
                raise ValueError('scalar bit budget must be positive')
            engine=self._engine
        # Iteration may execute user code, including close(). Do not hold
        # the workspace lock during preparation; recheck lifetime afterwards.
        raw=values if type(values) is bytes else engine.prepare_product_i64(
            values,max_factors=self._max_factors)
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('product workspace is closed')
            if len(raw)%8 or len(raw)//8>self._max_factors:
                raise ValueError('packed product length or factor budget exceeded')
            if len(raw)>engine._max_input_bytes:
                raise NativeInputLimit('native packed product input byte budget exceeded')
            n=len(raw)//8
            cap=min(engine._max_output_bytes,1+(min(max_bits,max(1,64*n))+7)//8)
            if self._out is None or C.sizeof(self._out)<cap:
                self._out=C.create_string_buffer(cap)
            engine._check(self._execute(self._handle,raw,len(raw),n,max_bits,
                engine._max_input_bytes,engine._max_output_bytes,self._out,cap,C.byref(self._written)))
            if not 1<=self._written.value<=cap:
                raise RuntimeError('invalid workspace output size')
            result=C.string_at(self._out,self._written.value)
            mag=int.from_bytes(result[1:],'little')
            return -mag if result[0] else mag


@dataclass(frozen=True)
class PackedPowerProduct:
    """Immutable compressed factors; count is record count, not expanded count.

    Native execution validates the framing, positive multiplicities and
    their sum. No trust in metadata for arithmetic admission.
    """
    payload: bytes
    count: int

    def __post_init__(self):
        budget(self.count,MAX_ENTRIES)
        if type(self.payload) is not bytes:
            raise TypeError('power product payload must be immutable bytes')
        if len(self.payload)>64*1024**2:
            raise ValueError('power product exceeds format byte ceiling')
        if (self.count==0 and self.payload) or self.count>len(self.payload)//9:
            raise ValueError('power product count or length mismatch')


class WideIntegerProductWorkspace:
    """Reusable scratch for immutable framed inputs; no result cache.

    Use a context manager or close explicitly. Calls are serialized and
    no input pointers are retained. Memory is not securely erased or
    physically quota-limited. Prepare inputs outside the workspace lock.
    """

    def __init__(self,engine,*,max_bits=2**21,max_factors=MAX_ENTRIES):
        if not budget(max_bits,2**24):
            raise ValueError('scalar bit budget must be positive')
        budget(max_factors,MAX_ENTRIES)
        lib=engine._lib
        try:
            create=lib.gtc_product_wide_workspace_create
            execute=lib.gtc_product_wide_workspace_execute
            free=lib.gtc_product_wide_workspace_free
        except AttributeError as exc:
            raise NotImplementedError('native library lacks wide product workspace') from exc
        size=C.c_size_t
        create.argtypes=[size,size,C.POINTER(C.c_void_p)]
        create.restype=C.c_int
        execute.argtypes=[C.c_void_p,C.c_char_p,size,size,size,size,size,
                          C.c_void_p,size,C.POINTER(size)]
        execute.restype=C.c_int
        grouped=getattr(lib,'gtc_product_wide_workspace_execute_grouped',None)
        if grouped is not None:
            grouped.argtypes=execute.argtypes
            grouped.restype=C.c_int
        self._execute_grouped=grouped
        adaptive=getattr(lib,'gtc_product_wide_workspace_execute_adaptive',None)
        if adaptive is not None:
            adaptive.argtypes=execute.argtypes
            adaptive.restype=C.c_int
        self._execute_adaptive=adaptive
        parallel=getattr(lib,'gtc_product_wide_workspace_execute_parallel',None)
        if parallel is not None:
            parallel.argtypes=execute.argtypes[:7]+[size]+execute.argtypes[7:]
            parallel.restype=C.c_int
        self._execute_parallel=parallel
        powers=getattr(lib,'gtc_product_wide_workspace_execute_powers',None)
        if powers is not None:
            powers.argtypes=execute.argtypes
            powers.restype=C.c_int
        self._execute_powers=powers
        free.argtypes=[C.c_void_p];free.restype=None
        self._engine=engine;self._execute=execute;self._lock=RLock()
        self._max_bits=max_bits;self._max_factors=max_factors
        self._out=None;self._written=size()
        handle=C.c_void_p()
        try:
            engine._check(create(max_factors,max_bits,C.byref(handle)))
            if not handle.value:
                raise RuntimeError('invalid wide product workspace handle')
            self._handle=handle
            self._finalizer=finalize(self,free,handle)
        except BaseException:
            if handle.value:free(handle)
            raise

    def close(self):
        with self._lock:
            self._finalizer()
            self._out=None

    def __enter__(self):
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('wide product workspace is closed')
        return self

    def __exit__(self,*exc):
        self.close()

    def __reduce_ex__(self,protocol):
        raise TypeError('product workspaces cannot be copied or serialized')

    def product(self,packed,*,max_bits=None,group_repeated=False,adaptive=False,workers=1):
        """Select ordinary, explicitly grouped, or adaptive exact products.

        Adaptive sampling selects grouping only when repetition is likely.
        The ordinary route remains the default; explicit grouping and
        adaptive selection are mutually exclusive.
        """
        if type(group_repeated) is not bool or type(adaptive) is not bool:
            raise TypeError('group_repeated and adaptive must be bools')
        if group_repeated and adaptive:
            raise ValueError('choose explicit grouping or adaptive selection, not both')
        if not budget(workers,4):
            raise ValueError('worker count must be positive')
        if workers!=1 and (not adaptive or group_repeated):
            raise ValueError('parallel workspace requires adaptive=True')
        if workers!=1 and self._execute_parallel is None:
            raise NotImplementedError('native library lacks parallel workspace')
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('wide product workspace is closed')
            if type(packed) is not PackedIntegerProduct:
                raise TypeError('require a PackedIntegerProduct')
            if max_bits is None:
                max_bits=self._max_bits
            if not budget(max_bits,self._max_bits):
                raise ValueError('scalar bit budget must be positive')
            if packed.count>self._max_factors:
                raise ValueError('product factor budget exceeded')
            engine=self._engine
            raw=packed.payload
            if len(raw)>engine._max_input_bytes:
                raise NativeInputLimit('native packed product input byte budget exceeded')
            upper=max(1,8*(len(raw)-5*packed.count))
            cap=min(engine._max_output_bytes,1+(min(max_bits,upper)+7)//8)
            if self._out is None or C.sizeof(self._out)<cap:
                self._out=C.create_string_buffer(cap)
            execute=(self._execute_adaptive if adaptive else
                     self._execute_grouped if group_repeated else self._execute)
            if execute is None:
                raise NotImplementedError('native library lacks requested product route')
            args=(self._handle,raw,len(raw),packed.count,max_bits,
                  engine._max_input_bytes,engine._max_output_bytes)
            if workers!=1:
                engine._check(self._execute_parallel(*args,workers,self._out,cap,C.byref(self._written)))
            else:
                engine._check(execute(*args,self._out,cap,C.byref(self._written)))
            if not 1<=self._written.value<=cap:
                raise RuntimeError('invalid wide workspace output size')
            result=C.string_at(self._out,self._written.value)
            mag=int.from_bytes(result[1:],'little')
            return -mag if result[0] else mag

    def product_powers(self,packed,*,max_bits=None):
        """Evaluate explicitly compressed powers on this owned workspace.

        The sum of multiplicities is bounded by the workspace factor limit.
        Native revalidates every record. The output buffer is sized from the
        requested bit ceiling (not the compressed input size).
        """
        with self._lock:
            if not self._finalizer.alive:
                raise ValueError('wide product workspace is closed')
            if type(packed) is not PackedPowerProduct:
                raise TypeError('require a PackedPowerProduct')
            if self._execute_powers is None:
                raise NotImplementedError('native library lacks power product route')
            if max_bits is None:
                max_bits=self._max_bits
            if not budget(max_bits,self._max_bits):
                raise ValueError('scalar bit budget must be positive')
            if packed.count>self._max_factors:
                raise ValueError('product factor budget exceeded')
            engine=self._engine
            raw=packed.payload
            if len(raw)>engine._max_input_bytes:
                raise NativeInputLimit('native power product input byte budget exceeded')
            cap=min(engine._max_output_bytes,1+(max_bits+7)//8)
            if self._out is None or C.sizeof(self._out)<cap:
                self._out=C.create_string_buffer(cap)
            engine._check(self._execute_powers(self._handle,raw,len(raw),packed.count,max_bits,
                engine._max_input_bytes,engine._max_output_bytes,self._out,cap,C.byref(self._written)))
            if not 1<=self._written.value<=cap:
                raise RuntimeError('invalid power product output size')
            result=C.string_at(self._out,self._written.value)
            mag=int.from_bytes(result[1:],'little')
            return -mag if result[0] else mag
