"""Bounded reusable binary operands for an explicit native integer dot."""
from dataclasses import dataclass
from struct import Struct

from .bounds import MAX_BITS, MAX_ENTRIES, bounded_items, budget

MAX_BINARY_DOT_BYTES = 64 * 1024**2
_MAX_WIDTH = (MAX_BITS + 7) // 8


@dataclass(frozen=True)
class BinaryDotOperand:
    """Immutable packed signed integers; not a public interchange format."""

    count: int
    width: int
    _payload: bytes

    def __post_init__(self):
        if not budget(self.count, MAX_ENTRIES) or not budget(self.width, _MAX_WIDTH):
            raise ValueError('binary dot operand must have positive count and width')
        if type(self._payload) is not bytes:
            raise TypeError('binary dot payload must be immutable bytes')
        if (len(self._payload) != self.width + self.count*(self.width+1)
                or len(self._payload) > MAX_BINARY_DOT_BYTES):
            raise ValueError('binary dot payload size mismatch or budget exceeded')

    @property
    def packed_payload_bytes(self):
        return len(self._payload)


def prepare_binary_dot_operand(values, *, max_packed_bytes=MAX_BINARY_DOT_BYTES):
    """Prepare one nonempty vector of exact integers for repeated native dots.

    Counts only the immutable byte payload, not the source values, temporary
    packing allocations or process RAM. The native kernel revalidates the
    declared maximum and canonical signs before publishing a result.
    """
    cap = budget(max_packed_bytes, MAX_BINARY_DOT_BYTES)
    if cap < 3:
        raise ValueError('binary dot packed byte budget exceeded')
    count_cap = min(MAX_ENTRIES, (cap-1)//2)
    if type(values) is tuple:
        if len(values) > count_cap:
            raise ValueError('binary dot packed byte or count budget exceeded')
        data = values
    else:
        data = bounded_items(values, count_cap)
    if not data:
        raise ValueError('binary dot operand must be nonempty')
    maximum = 0
    for value in data:
        if type(value) is not int:
            raise TypeError('binary dot requires integers')
        magnitude = abs(value)
        if magnitude > maximum:
            maximum = magnitude
    bits = maximum.bit_length()
    if bits > MAX_BITS:
        raise ValueError('binary dot coefficient bit budget exceeded')
    width = max(1, (bits+7)//8)
    stride = width+1
    size = width + len(data)*stride
    if size > cap:
        raise ValueError('binary dot packed byte budget exceeded')
    chunks = [maximum.to_bytes(width, 'little')]
    chunks.extend(abs(value).to_bytes(width, 'little') for value in data)
    chunks.append(bytes(value < 0 for value in data))
    return BinaryDotOperand(len(data), width, b''.join(chunks))


@dataclass(frozen=True)
class CompactDotOperand:
    """Immutable variable-width operand with omitted zeros."""

    count: int
    nonzeros: int
    width: int
    _payload: bytes

    def __post_init__(self):
        if not budget(self.count, MAX_ENTRIES) or not budget(self.width, _MAX_WIDTH):
            raise ValueError('compact dot operand must have positive count and width')
        budget(self.nonzeros, self.count)
        if type(self._payload) is not bytes:
            raise TypeError('compact dot payload must be immutable bytes')
        record_min = 3 if self.nonzeros == self.count else 7
        if not self.width + self.nonzeros*record_min <= len(self._payload) <= MAX_BINARY_DOT_BYTES:
            raise ValueError('compact dot payload size mismatch or budget exceeded')

    @property
    def packed_payload_bytes(self):
        return len(self._payload)


def _pack_compact(count, entries, cap):
    if not cap:
        raise ValueError('compact dot packed byte budget exceeded')
    records = []
    peak = magnitude_bytes = prev = 0
    for row in entries:
        if len(records) >= count:
            raise ValueError('compact dot entry count exceeded')
        if type(row) is not tuple or len(row)!=2:
            raise TypeError('compact dot entries must be (index, integer) tuples')
        ix,value = row
        if type(ix) is not int or not prev<=ix<count:
            raise ValueError('compact dot indices must be sorted, unique and in range')
        if type(value) is not int:
            raise TypeError('compact dot requires integers')
        if not value:
            raise ValueError('compact dot sparse entries must be nonzero')
        prev = ix+1
        mag = abs(value)
        width = (mag.bit_length()+7)//8
        if width>_MAX_WIDTH:
            raise ValueError('compact dot coefficient bit budget exceeded')
        if mag>peak:
            peak=mag
        magnitude_bytes+=width
        if 1 + magnitude_bytes + 2*(len(records)+1) > cap:
            raise ValueError('compact dot packed byte budget exceeded')
        records.append((ix,mag,width,value<0))
    width=max(1,(peak.bit_length()+7)//8)
    indexed=len(records)<count
    if width + magnitude_bytes + (6 if indexed else 2)*len(records)>cap:
        raise ValueError('compact dot packed byte budget exceeded')
    chunks=[peak.to_bytes(width,'little')]
    if indexed:
        for i,mag,size,neg in records:
            chunks.extend((i.to_bytes(4,'little'),(size | (32768 if neg else 0)).to_bytes(2,'little'),
                           mag.to_bytes(size,'little')))
    else:
        for _,mag,size,neg in records:
            chunks.extend(((size | (32768 if neg else 0)).to_bytes(2,'little'),
                           mag.to_bytes(size,'little')))
    return CompactDotOperand(count,len(records),width,b''.join(chunks))

# Small lengths dominate heterogeneous integer vectors. The wider case
# still packs a two-byte tag on demand, avoiding a large permanent table.
_COMPACT_TAG = tuple(tuple((i+sign).to_bytes(2,'little') for i in range(17))
                     for sign in (0,32768))
_PACK_COMPACT_TAG = Struct('<H').pack


def _pack_full_compact(data, cap):
    """One bounded output buffer; no retained record tuples for full support."""
    n=len(data)
    peak=max(max(data),-min(data))
    width=(peak.bit_length()+7)//8
    if width>_MAX_WIDTH:
        raise ValueError('compact dot coefficient bit budget exceeded')
    remaining=cap-width-2*n
    if remaining<n:
        raise ValueError('compact dot packed byte budget exceeded')
    out=bytearray(peak.to_bytes(width,'little'))
    append=out.extend
    for value in data:
        mag=abs(value)
        amount=(mag.bit_length()+7)//8
        remaining-=amount
        if remaining<0:
            raise ValueError('compact dot packed byte budget exceeded')
        negative=value<0
        append(_COMPACT_TAG[negative][amount] if amount<=16
               else _PACK_COMPACT_TAG(amount | (32768 if negative else 0)))
        append(mag.to_bytes(amount,'little'))
    return CompactDotOperand(n,n,width,bytes(out))


def prepare_compact_dot_operand(values, *, max_packed_bytes=MAX_BINARY_DOT_BYTES):
    """Pack a nonempty integer vector with minimal magnitudes and omitted zeros."""
    cap=budget(max_packed_bytes,MAX_BINARY_DOT_BYTES)
    if not cap:
        raise ValueError('compact dot packed byte budget exceeded')
    data=values if type(values) is tuple else bounded_items(values,MAX_ENTRIES)
    if not budget(len(data),MAX_ENTRIES):
        raise ValueError('compact dot operand must be nonempty')
    # Type-check before testing equality, so arbitrary objects cannot run
    # their comparison methods during this dispatch.
    if (type(data[0]) is int and data[0] and all(type(value) is int for value in data)
            and 0 not in data):
        return _pack_full_compact(data,cap)
    def entries():
        for i,value in enumerate(data):
            if type(value) is not int:
                raise TypeError('compact dot requires integers')
            if value:
                yield i,value
    return _pack_compact(len(data),entries(),cap)


def prepare_sparse_dot_operand(length, entries, *, max_packed_bytes=MAX_BINARY_DOT_BYTES):
    """Pack sorted, unique nonzero (index, int) entries without a dense vector."""
    if not budget(length,MAX_ENTRIES):
        raise ValueError('compact dot operand must be nonempty')
    return _pack_compact(length,entries,budget(max_packed_bytes,MAX_BINARY_DOT_BYTES))
