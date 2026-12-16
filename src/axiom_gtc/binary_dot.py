"""Bounded reusable binary operands for an explicit native integer dot."""
from dataclasses import dataclass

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
