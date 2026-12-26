"""Opt-in packed batch queries for the selected 64-allocated root-family CSS sector.

One logical qubit, 63 active coordinates and a fixed spectator. Purely numerical
complex outputs; all binary support, parity and syndrome algebra is exact.
"""
from dataclasses import dataclass
import numpy as np
from .css_code_sector import CSSCode,CSSCodeSector

SOURCE_ROOT_APEDP_COMMIT = "c2859609db5596bbd2c5037c6385560a8172f414"
SOURCE_ROOT_APEDP_SEARCH_BASE = 'aab065c2b8dfabc96e9dd1ca5919216f588310af'
SOURCE_ROOT_FAMILY_SHA256 = 'cb69ddfde72616985e9bdbb25b9dc65c623eb70ad9b066c5be727003317c7514'
SOURCE_ROOT_TIGHTENING_SHA256 = '8c43bd87d4bfaf6262620b7d90f8e688e1ca0c07d6fbd38ff7c53a71b9d09124'
ROOT64_X = (1852275042609, 3237538593619, 4728165425047, 9456330850094, 18263111718765, 35833593759723, 70923154826983, 141482377110783, 282529820762319, 563244008204463, 1126488016408926, 2252618410593165, 4504503523556907, 9007249399764327, 18014498799528654, 36028997599057308, 72057995198114616, 144115990396229232, 288231316082165201, 576460868070613651, 1152921736141227302, 2305843472282454604, 4611686944564909208)
ROOT64_Z = (99980193, 199960386, 304340261, 565324267, 1130648534, 2201826317, 4354735035, 8638850263, 17182054927, 34364109854, 68728219708, 137456439416, 274912878832, 549787193921, 1099574387842, 2199066172069, 4398061725419, 8796123450838, 17592246901676, 35184417481977, 70368754457171, 140737508914342, 281475017828684, 562949971460409, 1125899942920818, 2251799842559813, 4503599685119626, 9007199306632885, 18014398574104267, 36028797056814647, 72057594062475215, 144115188124950430, 288230376154836125, 576460752309672250, 1152921504619344500, 2305843009238689000, 4611686018477378000, 26496025, 45929515, 9223372036854775808)
ROOT64_LX, ROOT64_LZ = 143790809581, 9190391

MAX_BATCH_QUERIES=1_000_000


def root64_code():
    return CSSCode(64,ROOT64_X,ROOT64_Z,ROOT64_LX,ROOT64_LZ)


def root64_sector(state=(1,0)):
    return CSSCodeSector(root64_code(),state)


def _masks(values,ndim):
    # Strict uint64 binary arrays avoid implicit signed wrap or float truncation.
    if not isinstance(values,np.ndarray) or values.dtype!=np.dtype('uint64') or values.ndim!=ndim:
        raise ValueError('uint64 mask ndarray required')
    return values


def _parity(values):
    # Portable NumPy integer fold; works without NumPy 2's bitwise_count.
    v=values.copy()
    for bits in (32,16,8,4,2,1):v ^= v >> bits
    return v & np.uint64(1)


def _signature(values,tables):
    result=np.zeros(values.shape,dtype=np.uint64)
    for byte in range(8):
        result ^= tables[byte,(values >> (byte*8)) & np.uint64(255)]
    return result


@dataclass(frozen=True,init=False)
class RootCSS64Batch:
    """Batched immutable geometry; no physical basis expansion or decoder changes."""
    code: CSSCode
    _xtables: np.ndarray
    _ztables: np.ndarray

    def __init__(self):
        code=root64_code();object.__setattr__(self,'code',code)
        x=np.array(code._xtables,dtype=np.uint64);z=np.array(code._ztables,dtype=np.uint64)
        x.flags.writeable=False;z.flags.writeable=False
        object.__setattr__(self,'_xtables',x);object.__setattr__(self,'_ztables',z)

    def syndrome_pairs(self,x,z):
        x=_masks(x,1);z=_masks(z,1)
        if x.shape!=z.shape or x.size>MAX_BATCH_QUERIES:raise ValueError('syndrome batch shape/budget')
        return np.stack((_signature(x,self._xtables),_signature(z,self._ztables)),axis=1)

    def amplitude_queries(self,x,z,sign,logical,indices):
        """Return complex amplitude matrix for independent framed logical states.

        x/z: uint64 shape (N,), sign: int8 shape (N,) and +/-1, logical:
        complex128 shape (N,2) normalized, indices: uint64 shape (N,K).
        All supplied indices use the SparseQuantum LSB convention. Output has
        N*K entries, bounded globally and never interpreted as a full state.
        """
        x=_masks(x,1);z=_masks(z,1);indices=_masks(indices,2)
        n=x.size
        if n>MAX_BATCH_QUERIES or x.shape!=z.shape or indices.shape[0]!=n or indices.size>MAX_BATCH_QUERIES:raise ValueError('amplitude batch shape/budget')
        if not isinstance(sign,np.ndarray) or sign.dtype!=np.dtype('int8') or sign.shape!=(n,) or not np.all((sign==1)|(sign==-1)):raise ValueError('frame sign')
        if not isinstance(logical,np.ndarray) or logical.dtype!=np.dtype('complex128') or logical.shape!=(n,2) or not np.isfinite(logical).all() or not np.all(np.abs(np.sum(np.abs(logical)**2,axis=1)-1)<=1e-12):raise ValueError('normalized logical states required')
        words=indices^x[:,None]
        support=_signature(words,self._xtables)==0
        branch=_parity(words&np.uint64(self.code.lz))
        phases=1-2*_parity(words&z[:,None]).astype(np.int8)
        out=logical[np.arange(n)[:,None],branch]*sign[:,None]*phases*self.code._amplitude_scale
        return np.where(support,out,0j)
