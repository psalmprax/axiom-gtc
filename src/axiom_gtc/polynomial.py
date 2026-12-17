"""Bounded exact multivariate polynomials with adaptive Kronecker packing."""
from dataclasses import dataclass
from itertools import islice
from math import gcd
import ctypes as C
import struct

TERM_CAP=100000
DEGREE_CAP=2**31-1
COEFF_CAP=2**24
PACKED_CAP=2**24
PAIR_CAP=1000000
INPUT_BIT_CAP=2**27
SPARSE_BIT_WORK=2**29


def _limit(value,cap):
    if type(value) is not int:raise TypeError('exact integer limit required')
    if not 1<=value<=cap:raise ValueError('invalid polynomial limit')
    return value

@dataclass(frozen=True)
class SparsePolynomial:
    """Immutable canonical terms ((exponents...), coefficient), over Z."""
    variables:int
    terms:tuple

    def __post_init__(self):
        _limit(self.variables,16)
        if type(self.terms) is not tuple:raise TypeError('immutable terms required')
        if len(self.terms)>TERM_CAP:raise ValueError('polynomial term limit')
        previous=None;total=0
        for term in self.terms:
            if type(term) is not tuple or len(term)!=2:raise TypeError('immutable term pair required')
            powers,c=term
            if type(powers) is not tuple or len(powers)!=self.variables:raise ValueError('invalid monomial dimension')
            if any(type(e) is not int or not 0<=e<=DEGREE_CAP for e in powers):raise ValueError('invalid exponent')
            if type(c) is not int:raise TypeError('exact integer coefficient required')
            if not c or (previous is not None and powers<=previous):raise ValueError('require sorted distinct nonzero terms')
            width=c.bit_length();total+=width
            if width>COEFF_CAP or total>INPUT_BIT_CAP:raise ValueError('polynomial coefficient budget')
            previous=powers

    @classmethod
    def from_terms(cls,variables,terms):
        _limit(variables,16)
        items=list(islice(terms,TERM_CAP+1))
        if len(items)>TERM_CAP:raise ValueError('polynomial term limit')
        # Validate before sorting (no user-defined comparison or arithmetic).
        for item in items:
            if type(item) is not tuple or len(item)!=2:raise TypeError('immutable term pair required')
            powers,c=item
            if type(powers) is not tuple or len(powers)!=variables or any(type(e) is not int or not 0<=e<=DEGREE_CAP for e in powers):raise ValueError('invalid exponent')
            if type(c) is not int:raise TypeError('exact integer coefficient required')
        return cls(variables,tuple(sorted(items)))

    def multiply(self,other,*,strategy='auto',max_terms=TERM_CAP,
                 max_pairs=PAIR_CAP,max_coefficient_bits=COEFF_CAP,max_packed_bits=PACKED_CAP,
                 native_engine=None):
        """Exact product; packed path avoids enumerating all monomial pairs.

        max_pairs and SPARSE_BIT_WORK limit dictionary work; the packed
        path has its own max_packed_bits ceiling. Degree and coefficient
        limits are logical, not allocator or runtime quotas.
        """
        if type(other) is not SparsePolynomial or self.variables!=other.variables:raise ValueError('polynomial ring mismatch')
        if type(strategy) is not str or strategy not in ('auto','sparse','packed'):raise ValueError('invalid polynomial strategy')
        if native_engine is not None:
            from .native import NativeEngine
            if type(native_engine) is not NativeEngine:raise TypeError('require a NativeEngine')
        _limit(max_terms,TERM_CAP);_limit(max_pairs,PAIR_CAP);_limit(max_coefficient_bits,COEFF_CAP);_limit(max_packed_bits,PACKED_CAP)
        a,b=self.terms,other.terms;n=self.variables
        aw=max((c.bit_length() for _,c in a),default=0);bw=max((c.bit_length() for _,c in b),default=0)
        if max(aw,bw)>max_coefficient_bits:raise ValueError('input coefficient bit limit')
        if not a or not b:return SparsePolynomial(n,())
        da=[max(e[i] for e,_ in a) for i in range(n)];db=[max(e[i] for e,_ in b) for i in range(n)]
        if any(x+y>DEGREE_CAP for x,y in zip(da,db)):raise ValueError('result exponent limit')
        # Factor common monomial offsets and per-axis lattice strides.
        # Every support sum lies on the same resulting affine lattice.
        oa=[min(e[i] for e,_ in a) for i in range(n)]
        ob=[min(e[i] for e,_ in b) for i in range(n)]
        steps=[]
        for i in range(n):
            g=0
            for e,_ in a:g=gcd(g,e[i]-oa[i])
            for e,_ in b:g=gcd(g,e[i]-ob[i])
            steps.append(g or 1)
        offsets=[x+y for x,y in zip(oa,ob)]
        radices=[(x+y-o)//g+1 for x,y,o,g in zip(da,db,offsets,steps)]
        # Each convolution coefficient sums <= min(len(a),len(b)) products.
        # The balanced radix is strictly larger than twice that bound.
        slot=(aw+bw+min(len(a),len(b)).bit_length()+2+7)//8
        strides=[];slots=1
        for radix in radices:strides.append(slots);slots*=radix
        pairs=len(a)*len(b)
        eligible=slots*slot*8<=max_packed_bits
        if strategy=='packed' and not eligible:raise ValueError('packed polynomial bit budget')
        if eligible and (strategy=='packed' or (strategy=='auto' and pairs>=256 and slots<=2*pairs)):
            def encode(terms,origin):
                indexed=[(sum((e-o)//g*s for e,o,g,s in zip(powers,origin,steps,strides)),c) for powers,c in terms]
                size=(max(i for i,_ in indexed)+1)*slot
                positive=bytearray(size);negative=bytearray(size)
                for i,c in indexed:
                    (negative if c<0 else positive)[i*slot:(i+1)*slot]=abs(c).to_bytes(slot,'little')
                return int.from_bytes(positive,'little')-int.from_bytes(negative,'little')
            x,y=encode(a,oa),encode(b,ob)
            z=(native_engine.multiply_integer(x,y,max_bits=slots*slot*8)
               if native_engine is not None else x*y)
            sign=-1 if z<0 else 1
            raw=abs(z).to_bytes(slots*slot,'little');base=1<<(8*slot);half=base>>1;carry=0;out=[]
            for i in range(slots):
                c=int.from_bytes(raw[i*slot:(i+1)*slot],'little')+carry
                carry=int(c>=half)
                if carry:c-=base
                if c:
                    if len(out)==max_terms or c.bit_length()>max_coefficient_bits:raise ValueError('result polynomial budget')
                    exponents=[];j=i
                    for radix,g,o in zip(radices,steps,offsets):
                        j,e=divmod(j,radix);exponents.append(o+g*e)
                    out.append((tuple(exponents),sign*c))
            if carry:raise ArithmeticError('packed coefficient carry overflow')
            return SparsePolynomial(n,tuple(sorted(out)))
        if pairs>max_pairs or pairs*(aw+bw)>SPARSE_BIT_WORK:raise ValueError('sparse polynomial work budget')
        if native_engine is not None:
            return _native_sparse(self,other,native_engine,max_terms,max_pairs,max_coefficient_bits)
        result={}
        for x,c in a:
            for y,d in b:
                key=tuple(i+j for i,j in zip(x,y))
                value=result.get(key,0)+c*d
                if value:result[key]=value
                else:result.pop(key,None)
        if len(result)>max_terms or any(c.bit_length()>max_coefficient_bits for c in result.values()):raise ValueError('result polynomial budget')
        return SparsePolynomial(n,tuple(sorted(result.items())))

def _native_sparse(a,b,engine,max_terms,max_pairs,max_bits):
    """Native GMP sparse fallback; output framing is validated on decode."""
    from .native import NativeInputLimit
    lib=engine._lib
    fn=getattr(lib,'gtc_polynomial_exact_owned',None)
    release=getattr(lib,'gtc_arithmetic_buffer_free',None)
    if fn is None or release is None:raise NotImplementedError('native exact polynomial unavailable')
    S=C.c_size_t;V=C.c_void_p;P=C.c_char_p
    fn.argtypes=[P,S,P,S,S,S,S,S,S,S,C.POINTER(V),C.POINTER(S)]
    fn.restype=C.c_int;release.argtypes=[V];release.restype=None
    dim=a.variables;header=struct.Struct('<'+'I'*dim+'I')
    def encode(poly,remaining):
        if remaining<4:raise NativeInputLimit('native polynomial input budget')
        data=bytearray(struct.pack('<I',len(poly.terms)))
        for powers,c in poly.terms:
            size=1+(c.bit_length()+7)//8
            if len(data)+header.size+size>remaining:raise NativeInputLimit('native polynomial input budget')
            data.extend(header.pack(*powers,size));data.append(c<0)
            data.extend(abs(c).to_bytes(size-1,'little'))
        return bytes(data)
    x=encode(a,engine._max_input_bytes);y=encode(b,engine._max_input_bytes-len(x))
    out=V();written=S()
    try:
        engine._check(fn(x,len(x),y,len(y),dim,max_terms,max_pairs,max_bits,
                         engine._max_input_bytes,engine._max_output_bytes,C.byref(out),C.byref(written)))
        if not out.value or not 4<=written.value<=engine._max_output_bytes:raise RuntimeError('invalid native polynomial result')
        data=C.string_at(out,written.value)
    finally:
        if out.value:release(out)
    count=struct.unpack_from('<I',data)[0];pos=4;terms=[]
    if count>max_terms:raise RuntimeError('invalid native polynomial count')
    for _ in range(count):
        *powers,size=header.unpack_from(data,pos);pos+=header.size
        if size<2 or size>len(data)-pos or data[pos]>1 or not data[pos+size-1]:raise RuntimeError('invalid native polynomial coefficient')
        c=int.from_bytes(data[pos+1:pos+size],'little');terms.append((tuple(powers),-c if data[pos] else c));pos+=size
    if pos!=len(data):raise RuntimeError('invalid native polynomial framing')
    return SparsePolynomial(dim,tuple(terms))
