"""Bounded native sparse arithmetic with compressed integer intermediates."""
import ctypes as C
import struct
from threading import RLock
from weakref import finalize
from .bounds import budget, MAX_ENTRIES
from .native import NativeInputLimit, NativeOutputLimit

TERM_CAP=256
BIT_CAP=2**24
HYBRID_TERM_CAP=4096
HYBRID_CHAIN_CAP=1024

def _signed_fields(raw,term_cap):
    """Validate canonical NAF without dense materialization."""
    if type(raw) is not bytes:
        raise TypeError('require immutable signed bytes')
    if not 1<=len(raw)<=1+5*term_cap or (len(raw)-1)%5 or raw[0]>1:
        raise ValueError('invalid signed representation')
    terms=list(struct.iter_unpack('<IB',raw[1:]))
    if (not terms and raw[0]) or (terms and terms[-1][1]) or any(
        p>BIT_CAP or s>1 or (i and p<terms[i-1][0]+2)
        for i,(p,s) in enumerate(terms)):
        raise ValueError('invalid signed representation')
    width=terms[-1][0]+1-(len(terms)>1 and terms[-2][1]==1) if terms else 0
    if width>BIT_CAP:
        raise ValueError('signed bit ceiling exceeded')
    return terms,width

def signed_to_int(raw):
    """Explicit dense materialization of a canonical compressed result."""
    return _signed_to_int(raw,TERM_CAP)

def _signed_to_int(raw,term_cap):
    terms,width=_signed_fields(raw,term_cap)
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

def _hybrid_width(raw):
    if type(raw) is not bytes:
        raise TypeError('require immutable hybrid bytes')
    if len(raw)<2 or raw[0]>1:
        raise ValueError('invalid hybrid tag')
    if raw[0]==0:return _signed_fields(raw[1:],HYBRID_TERM_CAP)[1]
    if raw[1]>1 or (len(raw)==2 and raw[1]) or (len(raw)>2 and not raw[-1]):
        raise ValueError('invalid dense magnitude')
    width=0 if len(raw)==2 else 8*(len(raw)-3)+raw[-1].bit_length()
    if width>BIT_CAP:raise ValueError('hybrid bit ceiling exceeded')
    return width

def hybrid_to_int(raw):
    """Explicit materialization of a tagged exact hybrid result."""
    _hybrid_width(raw)
    if not raw[0]:return _signed_to_int(raw[1:],HYBRID_TERM_CAP)
    z=int.from_bytes(raw[2:],'little')
    return -z if raw[1] else z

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
        hybrid=getattr(lib,'gtc_sparse_arithmetic_hybrid',None)
        if hybrid is not None:
            hybrid.argtypes=[V,P,S,P,S,S,S,S,S,V,S,C.POINTER(S)]
            hybrid.restype=C.c_int
        self._hybrid=hybrid
        recompress=getattr(lib,'gtc_sparse_arithmetic_recompress',None)
        if recompress is not None:
            recompress.argtypes=[V,P,S,P,S,S,S,S,S,V,S,C.POINTER(S)]
            recompress.restype=C.c_int
        self._recompress=recompress
        owned=getattr(lib,'gtc_sparse_arithmetic_owned',None)
        release=getattr(lib,'gtc_arithmetic_buffer_free',None)
        if owned is not None and release is not None:
            owned.argtypes=[V,P,S,P,S,S,S,S,S,C.c_int,C.POINTER(V),C.POINTER(S)]
            owned.restype=C.c_int
            release.argtypes=[V];release.restype=None
        else:owned=None
        self._owned=owned;self._release=release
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
        return self._prepare_signed(terms,negative,TERM_CAP)

    def _prepare_signed(self,terms,negative,term_cap):
        if type(negative) is not bool:raise TypeError('negative must be a bool')
        data=bytearray([negative]);previous=-2;last=1
        for i,(p,d) in enumerate(terms):
            if i>=term_cap:raise ValueError('signed term ceiling exceeded')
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

    def multiply_polynomial_calibrated(self,a,b,profile):
        """Use an explicitly calibrated local worker profile; no online timing."""
        from .worker_calibration import SparseWorkerProfile
        if type(profile) is not SparseWorkerProfile:raise TypeError('require SparseWorkerProfile')
        return self.multiply_polynomial(a,b,workers=profile.choose(a,b))

    def prepare_hybrid_signed(self,terms,*,negative=False):
        """Prepare up to 4096 nonadjacent signed terms with a format tag."""
        raw=b'\0'+self._prepare_signed(terms,negative,HYBRID_TERM_CAP)
        _hybrid_width(raw);self._check_bytes(len(raw))
        return raw

    def prepare_hybrid_integer(self,value):
        if type(value) is not int:raise TypeError('exact integer required')
        width=value.bit_length()
        if width>BIT_CAP:raise ValueError('hybrid bit ceiling exceeded')
        self._check_bytes(2+(width+7)//8)
        return bytes((1,value<0))+abs(value).to_bytes((width+7)//8,'little')

    def multiply_hybrid(self,a,b,*,max_bits=2**21,workers=1,recompress=False):
        """Return tagged NAF or dense output; optional bounded re-sparsification."""
        if type(recompress) is not bool:raise TypeError('recompress must be a bool')
        fn=self._recompress if recompress else self._hybrid
        if fn is None:raise NotImplementedError('requested native hybrid multiplication unavailable')
        if not budget(max_bits,BIT_CAP) or not budget(workers,4):raise ValueError('positive bit/worker budget required')
        if type(a) is not bytes or type(b) is not bytes:raise TypeError('require immutable hybrid bytes')
        self._check_bytes(len(a)+len(b))
        aw,bw=_hybrid_width(a),_hybrid_width(b)
        if max(aw,bw)>max_bits:raise ValueError('hybrid operand bit ceiling exceeded')
        # Native chooses NAF only if no larger than dense; no large
        # output buffer for zero or small products.
        cap=2+(min(max_bits,aw+bw)+7)//8 if aw and bw else 2
        with self._lock:
            self._alive()
            if self._owned is not None:
                # The native publisher allocates only the chosen output size.
                # Drop any older dense-sized scratch from legacy calls.
                self._out=None
                out=C.c_void_p();written=C.c_size_t()
                try:
                    self._engine._check(self._owned(self._handle,a,len(a),b,len(b),max_bits,workers,
                        self._engine._max_input_bytes,self._engine._max_output_bytes,int(recompress),
                        C.byref(out),C.byref(written)))
                    if not out.value or not 2<=written.value<=min(cap,self._engine._max_output_bytes):
                        raise RuntimeError('invalid owned hybrid output')
                    return C.string_at(out,written.value)
                finally:
                    if out.value:self._release(out)
            return self._run(fn,(a,len(a),b,len(b),max_bits,workers),cap)

    def product_hybrid(self,operands,*,max_bits=2**21,workers=1,recompress=False):
        """Balanced hybrid chain, <=1024 factors; all inputs validated before zero.

        Aggregate encoded input bytes and each intermediate's transport
        must fit engine limits. Each intermediate obeys max_bits.
        Sparse pair work across the chain is capped at ten million.
        """
        if type(recompress) is not bool:raise TypeError('recompress must be a bool')
        if (self._recompress if recompress else self._hybrid) is None:raise NotImplementedError('requested native hybrid multiplication unavailable')
        if not budget(max_bits,BIT_CAP) or not budget(workers,4):raise ValueError('positive bit/worker budget required')
        items=[];total=0;zero=False
        for raw in operands:
            if len(items)>=HYBRID_CHAIN_CAP:raise ValueError('hybrid chain factor ceiling exceeded')
            if type(raw) is not bytes:raise TypeError('require immutable hybrid bytes')
            total+=len(raw);self._check_bytes(total)
            width=_hybrid_width(raw)
            if width>max_bits:raise ValueError('hybrid operand bit ceiling exceeded')
            zero|=not width;items.append(raw)
        with self._lock:
            self._alive()
            if zero or not items:
                result=b'\0\0' if zero else b'\1\0\1'
                if len(result)>self._engine._max_output_bytes:raise NativeOutputLimit('hybrid output byte budget exceeded')
                return result
            work=0
            while len(items)>1:
                nxt=[]
                for i in range(0,len(items)-1,2):
                    a,b=items[i:i+2]
                    if recompress or (not a[0] and not b[0]):
                        # Dense probes admit at most 64 terms. Charge a conservative
                        # upper bound even when the probe fails or GMP is selected.
                        pairs=(64 if a[0] else (len(a)-2)//5)*(64 if b[0] else (len(b)-2)//5)
                        if pairs<=1000000:work+=pairs
                        if work>10000000:raise ValueError('hybrid chain sparse pair budget exceeded')
                    nxt.append(self.multiply_hybrid(a,b,max_bits=max_bits,workers=workers,recompress=recompress))
                if len(items)%2:nxt.append(items[-1])
                items=nxt
            if len(items[0])>self._engine._max_output_bytes:raise NativeOutputLimit('hybrid output byte budget exceeded')
            return items[0]
