"""Bounded native sparse arithmetic with compressed integer intermediates."""
import ctypes as C
import struct
from threading import RLock
from weakref import finalize
from .bounds import budget, MAX_ENTRIES
from .native import NativeInputLimit

TERM_CAP=256
BIT_CAP=2**24

def signed_to_int(raw):
    """Explicit dense materialization of a canonical compressed result."""
    if type(raw) is not bytes:
        raise TypeError('require immutable signed bytes')
    if not 1<=len(raw)<=1+5*TERM_CAP or (len(raw)-1)%5 or raw[0]>1:
        raise ValueError('invalid signed representation')
    terms=list(struct.iter_unpack('<IB',raw[1:]))
    if (not terms and raw[0]) or (terms and terms[-1][1]) or any(
        p>BIT_CAP or s>1 or (i and p<terms[i-1][0]+2)
        for i,(p,s) in enumerate(terms)):
        raise ValueError('invalid signed representation')
    width=terms[-1][0]+1-(len(terms)>1 and terms[-2][1]==1) if terms else 0
    if width>BIT_CAP:
        raise ValueError('signed bit ceiling exceeded')
    if not terms:return 0
    # Propagate binary borrow across each gap by writing a run of ones.
    # This avoids repeated full-width Python shifts and subtractions.
    buf=bytearray((width+7)//8)
    borrow=0;previous=0
    for bit,sg in terms:
        if borrow and previous<bit:
            lo,hi=previous//8,bit//8
            if lo==hi:buf[lo]|=(1<<(bit%8))-(1<<(previous%8))
            else:
                buf[lo]|=255^((1<<(previous%8))-1)
                if hi>lo+1:buf[lo+1:hi]=b'\xff'*(hi-lo-1)
                if bit%8:buf[hi]|=(1<<(bit%8))-1
        c=(-1 if sg else 1)+borrow
        if c&1:buf[bit//8]|=1<<(bit%8)
        borrow=c//2;previous=bit+1
    if borrow:raise ArithmeticError('invalid signed borrow')
    z=int.from_bytes(buf,'little')
    return -z if raw[0] else z

class SparseArithmeticWorkspace:
    """Reusable scratch; serialize native execution and close, not user iterators.

    Integer results and intermediates are bounded to 256 NAF terms;
    rejection is explicit if the sparse representation ceases to fit.
    Polynomial inputs are at most 256 sorted nonzero int16 coefficients.
    No implicit dense fallback, result cache, secure wipe or physical quota.
    """
    def __init__(self,engine):
        lib=engine._lib
        try:
            create=lib.gtc_sparse_arithmetic_create
            free=lib.gtc_sparse_arithmetic_free
            execute=lib.gtc_sparse_arithmetic_execute
            chain=lib.gtc_sparse_arithmetic_chain
        except AttributeError as exc:
            raise NotImplementedError('native sparse arithmetic unavailable') from exc
        S=C.c_size_t;V=C.c_void_p;P=C.c_char_p
        create.argtypes=[C.POINTER(V)];create.restype=C.c_int
        free.argtypes=[V];free.restype=None
        execute.argtypes=[V,P,S,P,S,S,S,S,S,S,V,S,C.POINTER(S)];execute.restype=C.c_int
        chain.argtypes=[V,P,S,S,S,S,S,S,V,S,C.POINTER(S)];chain.restype=C.c_int
        self._engine=engine;self._execute=execute;self._chain=chain
        self._lock=RLock();self._out=None;self._written=S()
        h=V()
        try:
            engine._check(create(C.byref(h)))
            if not h.value:raise RuntimeError('invalid sparse workspace handle')
            self._handle=h;self._finalizer=finalize(self,free,h)
        except BaseException:
            if h.value:free(h)
            raise

    def close(self):
        with self._lock:
            self._finalizer();self._out=None

    def __enter__(self):
        with self._lock:
            self._alive()
        return self

    def __exit__(self,*exc):
        self.close()

    def __reduce_ex__(self,protocol):
        raise TypeError('workspaces cannot be copied or serialized')

    def _alive(self):
        if not self._finalizer.alive:raise ValueError('sparse workspace is closed')

    def _check_bytes(self,n):
        if n>self._engine._max_input_bytes:
            raise NativeInputLimit('sparse input byte budget exceeded')

    def prepare_signed(self,terms,*,negative=False):
        if type(negative) is not bool:raise TypeError('negative must be a bool')
        data=bytearray([negative]);previous=-2;last=1
        for i,(p,d) in enumerate(terms):
            if i>=TERM_CAP:raise ValueError('signed term ceiling exceeded')
            budget(p,BIT_CAP)
            if type(d) is not int:raise TypeError('digit must be an exact integer')
            if d not in (-1,1) or p<previous+2:raise ValueError('invalid nonadjacent signed digit')
            self._check_bytes(len(data)+5)
            data.extend(struct.pack('<IB',p,d<0));previous=p;last=d
        if last<0 or (len(data)==1 and negative):raise ValueError('invalid signed magnitude')
        self._check_bytes(len(data))
        return bytes(data)

    def prepare_polynomial(self,terms):
        data=bytearray();previous=-1
        for i,(degree,coefficient) in enumerate(terms):
            if i>=TERM_CAP:raise ValueError('polynomial term ceiling exceeded')
            budget(degree,BIT_CAP)
            if type(coefficient) is not int:raise TypeError('coefficient must be an exact integer')
            if not -32768<=coefficient<=32767 or not coefficient or degree<=previous:
                raise ValueError('require sorted distinct degrees and nonzero int16 coefficients')
            self._check_bytes(len(data)+6)
            data.extend(struct.pack('<Ih',degree,coefficient));previous=degree
        return bytes(data)

    @staticmethod
    def _signed_bytes(raw):
        if type(raw) is not bytes:raise TypeError('require immutable signed bytes')
        if not 1<=len(raw)<=1281 or (len(raw)-1)%5:raise ValueError('invalid signed length')

    @staticmethod
    def _poly_bytes(raw):
        if type(raw) is not bytes:raise TypeError('require immutable polynomial bytes')
        if len(raw)>1536 or len(raw)%6:raise ValueError('invalid polynomial length')

    def _run(self,fn,args,cap):
        cap=min(self._engine._max_output_bytes,max(1,cap))
        if self._out is None or C.sizeof(self._out)<cap:self._out=C.create_string_buffer(cap)
        self._engine._check(fn(self._handle,*args,self._engine._max_input_bytes,
            self._engine._max_output_bytes,self._out,cap,C.byref(self._written)))
        if self._written.value>cap:raise RuntimeError('invalid sparse output size')
        return C.string_at(self._out,self._written.value)

    def multiply_signed(self,a,b,*,max_bits=2**21,workers=1):
        self._signed_bytes(a);self._signed_bytes(b);self._check_bytes(len(a)+len(b))
        if not budget(max_bits,BIT_CAP) or not budget(workers,4):raise ValueError('positive bit/worker budget required')
        with self._lock:
            self._alive()
            return self._run(self._execute,(a,len(a),b,len(b),0,max_bits,workers),1281)

    def product_signed(self,operands,*,max_bits=2**21,workers=1):
        if not budget(max_bits,BIT_CAP) or not budget(workers,4):raise ValueError('positive bit/worker budget required')
        data=bytearray();count=0
        for raw in operands:
            if count>=MAX_ENTRIES:raise ValueError('factor ceiling exceeded')
            self._signed_bytes(raw);self._check_bytes(len(data)+4+len(raw))
            data.extend(struct.pack('<I',len(raw)));data.extend(raw);count+=1
        raw=bytes(data)
        with self._lock:
            self._alive()
            return self._run(self._chain,(raw,len(raw),count,max_bits,workers),1281)

    def multiply_polynomial(self,a,b,*,workers=1):
        self._poly_bytes(a);self._poly_bytes(b);self._check_bytes(len(a)+len(b))
        if not budget(workers,4):raise ValueError('positive worker budget required')
        with self._lock:
            self._alive()
            raw=self._run(self._execute,(a,len(a),b,len(b),1,BIT_CAP,workers),12*(len(a)//6)*(len(b)//6))
            if len(raw)%12:raise RuntimeError('invalid polynomial output')
            return tuple(struct.iter_unpack('<Iq',raw))
