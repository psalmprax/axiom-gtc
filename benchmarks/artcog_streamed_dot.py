"""Research-only bounded decode-and-accumulate BF16 exact matrix-vector dot.

Uses the lossless sidecar codec, validates each record independently, and
discards it after exact accumulation. Never materializes the full matrix.
No kernel fusion, hardware performance, or original-model logit claim.
"""
from __future__ import annotations

import math
import struct
import numpy as np

from benchmarks.artcog_lossless import MAGIC, BLOCK, MAX_WORDS, unpack_words, exact_dot_integers


def streamed_exact_batch(encoded, vectors):
    """Decode each weight block once for an exact finite BF16 batch."""
    data = memoryview(encoded)
    if len(data) < 13 or bytes(data[:4]) != MAGIC or data[4] != 2:
        raise ValueError("two-dimensional weight matrix required")
    rows, cols = struct.unpack_from("<II", data, 5)
    count_total = math.prod((rows, cols))
    if not rows or not cols or count_total > MAX_WORDS:
        raise ValueError("invalid bounded weight shape")
    v = np.asarray(vectors)
    if v.ndim != 2 or v.shape[1] != cols or not 1<=v.shape[0]<=32 or v.dtype.kind != "u" or v.dtype.itemsize != 2:
        raise ValueError("matching finite BF16 uint16 batch of 1–32 vectors required")
    if len(data)-13 < 9*((count_total+BLOCK-1)//BLOCK):
        raise ValueError("truncated blocks")
    if np.any((v >> 7 & 255) == 255):
        raise ValueError("nonfinite BF16 vector")
    result = [[0]*rows for _ in range(len(v))]
    pos = 13
    for start in range(0, count_total, BLOCK):
        count = min(BLOCK, count_total-start)
        if pos+9 > len(data):
            raise ValueError("truncated block header")
        _, size, _ = struct.unpack_from("<BII", data, pos)
        end = pos+9+size
        if size > 2*count or end > len(data):
            raise ValueError("invalid block length")
        # A standalone rank-1 record reuses the codec's full validation.
        block = unpack_words(MAGIC+b"\x01"+struct.pack("<I",count)+bytes(data[pos:end]),
                             max_words=BLOCK)
        pos = end
        offset = 0
        while offset < count:
            row, col = divmod(start+offset, cols)
            take = min(cols-col, count-offset)
            for i,vector in enumerate(v):
                subtotal, scale = exact_dot_integers(block[offset:offset+take],vector[col:col+take])
                assert scale == -266
                result[i][row] += subtotal
            offset += take
    if pos != len(data):
        raise ValueError("trailing bytes")
    return result, -266


def streamed_exact_matvec(encoded, vector):
    """Return exact integer row totals and common scale exponent -266."""
    v = np.asarray(vector)
    if v.ndim != 1:
        raise ValueError("vector required")
    result, scale = streamed_exact_batch(encoded, v[None,:])
    return result[0], scale


def round_once_binary64(total):
    """Round a bounded exact BF16 accumulated dot to binary64 once.

    Products of finite BF16 values have minimum nonzero magnitude 2**-266,
    safely inside binary64's normal range. Scaling by 2**-266 is exact
    after integer-to-binary64 rounding at this study's bounded input size.
    """
    if type(total) is not int or total.bit_length()>560:
        raise ValueError("invalid bounded exact accumulator")
    return math.ldexp(float(total), -266)
