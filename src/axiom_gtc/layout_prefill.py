"""Lossless storage changes, register blocking and residual epilogues for INT8."""
import ctypes as c
from functools import lru_cache
import hashlib
from itertools import product
import numpy as np
from .tile_prefill import Prefill, _compile, _generate, source

# Storage bytes per signed coefficient, narrow/full stripe, residual fusion.
OPTIONS = tuple(product((1, 2, 4), (0, 1), (0, 1)))
CONTROL = (1, 1, 0)


@lru_cache(maxsize=1)
def layout_runtime():
    blocks = [source(), "#if defined(__x86_64__)"]
    tables = []
    for bits, size, full, add in product((256, 512), (1, 2, 4), range(2), range(2)):
        unroll = (2 if bits == 512 else 1)*(1+full)
        names = ["NULL", "NULL"]
        for b in range(2, 7):
            name = f"op{bits}_{size}_{full}_{add}_{b}"
            blocks.append(_generate(bits, b, unroll, size, bool(add), name))
            names.append(name)
        tables.append("{"+",".join(names)+"}")
    blocks.append("static project_tile methods[][7]={"+",".join(tables)+"};")
    blocks.append("""
int layout(const void *const *w,int d,int n,int layers,int pos,
           const uint8_t *tokens,int len,const uint8_t *sizes,int count,
           int bits,float *kv,float *out,float *work,int capacity,
           const void *const *packed,int variant) {
    if (!packed || variant<0 || variant>=12 || !sizes || count<1 || count>4096) return -1;
    for(int i=0;i<count;i++) if(sizes[i]>6) return -1;
    int offset=(bits==512 ? 12 : 0)+(variant & ~1);
    return execute_tiles(w,d,n,layers,pos,tokens,len,sizes,count,bits,kv,out,work,capacity,
                         packed,methods[offset],variant%2 ? methods[offset+1] : NULL);
}
#endif
""")
    obj, binary = _compile("\n".join(blocks))
    obj.layout.argtypes = obj.prefill.argtypes+[c.POINTER(c.c_void_p), c.c_int]
    obj.layout.restype = c.c_int
    return obj, binary


def _matrices(d):
    # Source order is head, then qkv, out, up and down for every layer.
    return [256]+[3*d._d, d._d, 2*d._d, d._d]*d._layers


def extra_bytes(d, storage):
    if type(storage) is not int or storage not in (1, 2, 4):
        raise ValueError("invalid coefficient size")
    if storage == 1:
        return 0
    return sum((a.nbytes-m*4)*storage+m*4 for a, m in zip(d._weights[2:], _matrices(d)))


def _expand(packed, rows, storage):
    raw = packed.reshape(rows//64, -1)
    target = np.empty((len(raw), 256+(raw.shape[1]-256)*storage), dtype=np.uint8)
    target[:, :256] = raw[:, :256]
    # Do not multiply by scales here. That would move a rounding boundary.
    target[:, 256:].view(np.float16 if storage == 2 else np.float32)[:] = raw[:, 256:].view(np.int8)
    return target


class LayoutPrefill(Prefill):
    """The original packed decoder remains available for suffix and step calls."""
    def __init__(self, decoder, option, *, bits=None, budget=0):
        if (type(option) is not tuple or any(type(i) is not int for i in option)
                or option not in OPTIONS or type(budget) is not int or budget < 0):
            raise ValueError("invalid layout or extra byte budget")
        super().__init__(decoder, bits=bits, maximum=6)
        self.extra = extra_bytes(decoder, option[0])
        if self.extra > budget:
            raise MemoryError("retained expanded weights exceed budget")
        self.lib, binary = layout_runtime()
        self._slot = OPTIONS.index(option)
        self.binary = hashlib.sha256(f"{binary}/{self._slot}".encode()).hexdigest()
        if self.extra:
            self._expanded = decoder._weights[:2]+tuple(
                _expand(w, m, option[0]) for w, m in zip(decoder._weights[2:], _matrices(decoder)))
            self._ptrs = (c.c_void_p*len(self._expanded))(*(a.ctypes.data for a in self._expanded))
        else:
            self._ptrs = decoder._buffers

    def _invoke(self, d, ids, sizes, out):
        return self.lib.layout(d._buffers, d._d, d._context, d._layers, d._pos,
                               ids, len(ids), sizes, len(sizes), self.bits, d._kv,
                               out, self.work, self.work.size, self._ptrs, self._slot)


def batch(session, prompts, *, share=True):
    """Return all logits in input order. The session is empty on return."""
    from scientia_x.prefix_schedule import schedule
    from scientia_x.tile_search import balanced
    d = session.decoder
    if d._pos != 0:
        raise ValueError("dedicated empty decoder required")
    if share == "auto":
        plan = schedule(prompts)
        if 4*plan.positions > 3*plan.original:
            plan = schedule(prompts, share=False)
    else:
        plan = schedule(prompts, share=share)
    if any(len(x) > d._context for x in prompts):
        raise ValueError("prompt exceeds decoder context")
    out = [None]*len(prompts)
    previous = None
    try:
        for i, common in plan.steps:
            x = prompts[i]
            d._pos = common
            if common == len(x):
                output = previous[:common].copy()
            else:
                tail = x[common:]
                output = session(tail, balanced(len(tail), min(6, session.maximum)))
                if common:
                    output = np.concatenate((previous[:common], output))
            previous = out[i] = output
        return out, plan.positions
    finally:
        d.reset()
        d._kv.fill(0)
