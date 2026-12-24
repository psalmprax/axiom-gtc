"""Opt-in CPU prefill for GTC's format-4 decoder. Only emit a closed grammar."""
import ctypes as c
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from .native_byte import NativeDecoder

ROOT = Path(__file__).parent


def projection(bits, b):
    """Reuse each converted INT8 vector across b independent positions."""
    if type(bits) is not int or bits not in (256, 512) or type(b) is not int or not 2 <= b <= 12:
        raise ValueError("invalid specialization")
    # Leave registers for input broadcasts and converted weights.
    unroll = (4 if bits == 512 else 2) if b <= 6 else (2 if bits == 512 else 1)
    return _generate(bits, b, unroll, 1, False, f"p{bits}_{b}")


def _generate(bits, b, unroll, storage, add, name):
    """Emit an unrolled microkernel for validated, internal plan coordinates."""
    lanes = bits//32
    dtype = {1: "int8_t", 2: "uint16_t", 4: "float"}[storage]
    inc = lanes*unroll
    vec, op = f"__m{bits}", f"_mm{bits}"
    load = "_mm_loadu_si128" if bits == 512 else "_mm_loadl_epi64"
    lines = [f"""static SIMD{bits} void {name}(const void *w,const float *x,float *y,int m,int n) {{
    for(int r=0;r<m;r+=64) {{
        const uint8_t *base=(const uint8_t*)w+(size_t)(r/64)*(n*64*{storage}+256);
        const float *scale=(const float*)base;
        for(int off=0;off<64;off+={inc}) {{
            const {dtype} *start=(const {dtype}*)(base+256)+off;"""]
    for i in range(b):
        for k in range(unroll):
            lines.append(f"{vec} s{i}_{k}={op}_setzero_ps();")
    lines.append(f"for(int j=0;j<n;++j) {{ const {dtype} *v=start+64*j;")
    for k in range(unroll):
        addr = f"(v+{k*lanes})"
        if storage == 1:
            val = f"{op}_cvtepi32_ps({op}_cvtepi8_epi32({load}((const __m128i*){addr})))"
        elif storage == 2:
            raw = (f"_mm256_loadu_si256((const __m256i*){addr})" if bits == 512
                   else f"_mm_loadu_si128((const __m128i*){addr})")
            val = f"{op}_cvtph_ps({raw})"
        else:
            val = f"{op}_loadu_ps({addr})"
        lines.append(f"{vec} w{k}={val};")
    for i in range(b):
        lines.append(f"{vec} t{i}={op}_set1_ps(x[{i}*n+j]);")
        for k in range(unroll):
            lines.append(f"s{i}_{k}={op}_fmadd_ps(t{i},w{k},s{i}_{k});")
    lines.append("}")
    for k in range(unroll):
        lines.append(f"{vec} factor{k}={op}_loadu_ps(scale+off+{k*lanes});")
        for i in range(b):
            dst = f"y+{i}*m+r+off+{k*lanes}"
            prod = f"{op}_mul_ps(s{i}_{k},factor{k})"
            if add:
                # The residual must see the rounded product. Prevent contraction
                # of the row scale into a different floating-point operation.
                lines.append(f"{{ {vec} v={prod};")
                lines.append('__asm__("" : "+v"(v));')
                lines.append(f"{op}_storeu_ps({dst},{op}_add_ps({op}_loadu_ps({dst}),v)); }}")
            else:
                lines.append(f"{op}_storeu_ps({dst},{prod});")
    return "\n".join(lines+["}}}"])


def source():
    kernels = "\n".join(projection(bits, b) for bits in (256, 512) for b in range(2, 13))
    return (ROOT/"tile_prefill.c").read_text().replace("/* GENERATED_PROJECTIONS */", kernels)


@lru_cache(maxsize=1)
def runtime():
    return _compile(source())


def _compile(code):
    with TemporaryDirectory() as td:
        path = Path(td)/"prefill.c"
        path.write_text(code)
        lib = path.with_suffix(".so")
        subprocess.run(["cc", "-shared", "-fPIC", "-O3", "-std=c11", "-I", str(ROOT),
                        str(path), "-lm", "-o", str(lib)], check=True)
        binary = hashlib.sha256(lib.read_bytes()).hexdigest()
        obj = c.CDLL(str(lib))
    if not obj.prefill_caps():
        raise RuntimeError("prefill requires AVX2, FMA and F16C")
    inp = np.ctypeslib.ndpointer(np.uint8, 1, flags=("C_CONTIGUOUS", "ALIGNED"))
    buf = np.ctypeslib.ndpointer(np.float32, 1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    obj.prefill.argtypes = ([c.POINTER(c.c_void_p)]+[c.c_int]*4+
                            [inp, c.c_int, inp, c.c_int, c.c_int, buf, buf, buf, c.c_int])
    obj.prefill.restype = c.c_int
    return obj, binary


class Prefill:
    """One mutable session. Decoder.step can continue immediately after a prompt."""
    def __init__(self, decoder, *, bits=None, maximum=12):
        if not isinstance(decoder, NativeDecoder) or decoder._format != 4:
            raise ValueError("requires INT8 NativeDecoder with INT8 head")
        self.lib, self.binary = runtime()
        self.decoder = decoder
        supported = self.lib.prefill_caps()
        self.bits = supported if bits is None else bits
        if (type(self.bits) is not int or self.bits not in (256, 512) or self.bits > supported or
                type(maximum) is not int or not 1 <= maximum <= 12):
            raise ValueError("unsupported vector or tile width")
        self.maximum = maximum
        self.work = np.empty(8*maximum*decoder._d+decoder._context, dtype=np.float32)

    def __call__(self, tokens, plan):
        d = self.decoder
        if (type(tokens) is not bytes or not 1 <= len(tokens) <= d._context-d._pos or
                type(plan) is not tuple or not 1 <= len(plan) <= len(tokens) or
                any(type(b) is not int or not 1 <= b <= self.maximum for b in plan)
                or sum(plan) != len(tokens)):
            raise ValueError("invalid prompt or tile schedule")
        ids = np.frombuffer(tokens, dtype=np.uint8)
        sizes = np.asarray(plan, dtype=np.uint8)
        out = np.empty(len(tokens)*256, dtype=np.float32)
        rc = self._invoke(d, ids, sizes, out)
        if rc or not np.isfinite(out).all():
            raise ArithmeticError("prefill failed")
        d._pos += len(ids)
        return out.reshape(-1, 256)

    def _invoke(self, d, ids, sizes, out):
        return self.lib.prefill(d._buffers, d._d, d._context, d._layers, d._pos,
                                ids, len(ids), sizes, len(sizes), self.bits, d._kv,
                                out, self.work, self.work.size)
