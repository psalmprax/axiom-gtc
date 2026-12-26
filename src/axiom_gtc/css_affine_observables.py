"""Opt-in compact CSS sector measurements without expanding affine support.

A known single-logical CSS affine sector admits exact Pauli expectation signs,
logical-amplitude contractions, and computational-basis sampling from independent
generator coefficients. No arbitrary physical circuit or coherent syndrome
superposition is claimed.
"""
import numpy as np
from .css_code_sector import CSSCodeSector,parity

def pauli_expectation(sector,x,z=0):
    """Expectation of Hermitian i^wt(x&z) X^x Z^z on the framed encoded state."""
    if not isinstance(sector,CSSCodeSector):raise ValueError('CSS sector required')
    code=sector.code;code.mask(x);code.mask(z)
    if code.syndrome(x,z)!=(0,0):return 0j
    a=parity(x,code.lz);b=parity(z,code.lx)
    v=sector.state.copy()
    if b:v[1]*=-1
    if a:v=v[::-1].copy()
    phase=(1j)**((x&z).bit_count()%4)
    if parity(x,sector.z)^parity(z,sector.x):phase=-phase
    return complex(phase*np.vdot(sector.state,v))

def generator_tables(code):
    """Small byte-indexed translator from uniform stabilizer coefficients."""
    out=[]
    for i in range(0,len(code.sx),8):
        tab=[0]
        for g in code.sx[i:i+8]:tab += [v^g for v in tab]
        out.append(np.asarray(tab,dtype=np.uint64))
    return out

def sample_z(sector,count,*,seed=261226):
    """Seeded computational-basis samples with no enumeration of support.

    Uses independent uniform stabilizer coefficients and logical branch sampled
    from |alpha|², |beta|². Returned site-zero LSB indices match SparseQuantum.
    Numeric RNG probabilities are binary64; exact finite algebra for masks.
    """
    if not isinstance(sector,CSSCodeSector) or type(count) is not int or not 1<=count<=1_000_000 or type(seed) is not int or seed<0:raise ValueError('sample domain')
    if not np.isfinite(sector.state).all() or abs(float(np.vdot(sector.state,sector.state).real)-1)>1e-12:raise ValueError('normalized sector required')
    code=sector.code;n=len(code.sx);rng=np.random.default_rng(seed)
    branch=(rng.random(count)>=abs(sector.state[0])**2)
    raw=rng.integers(0,1<<n,size=count,dtype=np.uint64)
    words=np.zeros(count,dtype=np.uint64)
    for i,tab in enumerate(generator_tables(code)):
        idx=(raw>>(8*i))&np.uint64(255);words^=tab[idx]
    words^=np.where(branch,np.uint64(code.lx),np.uint64(0));words^=np.uint64(sector.x)
    return words
