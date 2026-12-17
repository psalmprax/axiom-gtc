"""Opt-in immutable unit-support intersections (not weighted multiplication)."""
from dataclasses import dataclass
from sys import int_info

_MAX_ROWS = 100_000
_MAX_INNER = 100_000
_MAX_ENTRIES = 200_000
_MAX_QUERIES = 100_000
_MAX_WORK = 10_000_000
_MAX_BITSET_BYTES = 16_000_000


def _integer(x, lo, hi, label):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"invalid {label}")
    return x


def _check_pattern(rows, inner, remaining, reuse_bytes):
    if type(rows) is not tuple or len(rows) > _MAX_ROWS:
        raise ValueError("unit support must be a bounded immutable tuple of rows")
    # Check row counts before walking their contents or constructing indexes.
    for row in rows:
        if type(row) is not tuple or len(row) > remaining:
            raise ValueError("unit support entry budget exceeded or row not a tuple")
        remaining -= len(row)
    for row in rows:
        last = -1
        for k in row:
            if type(k) is not int or not last < k < inner:
                raise ValueError("support indices must be sorted, unique and in range")
            last = k
        if row:
            reuse_bytes += (last // 8) + 1
    return remaining, reuse_bytes


def _bits(row):
    if not row:
        return 0
    data = bytearray((row[-1] // 8) + 1)
    for k in row:
        data[k >> 3] |= 1 << (k & 7)
    return int.from_bytes(data, "little")


@dataclass(frozen=True)
class _SupportPlan:
    """Immutable plan; each output is |left-row support ∩ right-column support|."""
    _left: tuple
    _right: tuple
    _mode: str
    logical_bitset_bytes: int

    @property
    def mode(self):
        return self._mode

    def execute(self, queries, *, max_query_work=_MAX_WORK):
        work_cap = _integer(max_query_work, 0, _MAX_WORK, "query work cap")
        if type(queries) is not tuple or len(queries) > _MAX_QUERIES:
            raise ValueError("queries must be a bounded immutable tuple")
        bitset = self._mode == "bitset"
        work = 0
        for q in queries:
            if type(q) is not tuple or len(q) != 2:
                raise ValueError("query must be a coordinate pair")
            i, j = q
            if (type(i) is not int or type(j) is not int or
                    not 0 <= i < len(self._left) or not 0 <= j < len(self._right)):
                raise ValueError("query is out of range")
            a, b = self._left[i], self._right[j]
            if bitset:
                # Model aligned intersection plus popcount per shorter int digit.
                digits = (min(a.bit_length(), b.bit_length()) + int_info.bits_per_digit - 1) // int_info.bits_per_digit
                work += 1 + 2 * digits
            else:
                work += 1 + min(len(a), len(b))
            if work > work_cap:
                raise ValueError("unit-support query work budget exceeded")
        if bitset:
            return tuple((self._left[i] & self._right[j]).bit_count() for i, j in queries)
        return tuple(len(self._left[i] & self._right[j]) for i, j in queries)


def prepare_unit_support_intersection(left_rows, right_columns, *, inner,
                                      expected_calls=1, bitset_break_even_calls=None,
                                      max_entries=_MAX_ENTRIES,
                                      max_bitset_bytes=_MAX_BITSET_BYTES):
    """Prepare static unweighted support; duplicates are invalid, not deduplicated.

    Default is indexed sets. Dense bitsets are eligible only if caller provides
    a measured break-even threshold, expects at least that many calls and the
    logical byte payload fits. This cap is encoded bit length, not heap/RSS.
    Shape/entries are fixed across calls; output query order and duplicates
    are preserved. No heuristic or dispatch behavior elsewhere is changed.
    """
    _integer(inner, 0, _MAX_INNER, "inner dimension")
    _integer(expected_calls, 1, _MAX_WORK, "expected call count")
    if bitset_break_even_calls is not None:
        _integer(bitset_break_even_calls, 2, _MAX_WORK, "break-even call count")
    left_over = _integer(max_entries, 0, _MAX_ENTRIES, "input entry cap")
    byte_cap = _integer(max_bitset_bytes, 0, _MAX_BITSET_BYTES, "bitset byte cap")
    left_over, size = _check_pattern(left_rows, inner, left_over, 0)
    shared = right_columns is left_rows
    if not shared:
        _, size = _check_pattern(right_columns, inner, left_over, size)
    eligible = (bitset_break_even_calls is not None and
                expected_calls >= bitset_break_even_calls and size <= byte_cap)
    build = _bits if eligible else frozenset
    left = tuple(map(build, left_rows))
    right = left if shared else tuple(map(build, right_columns))
    return _SupportPlan(left, right, "bitset" if eligible else "indexed",
                        size if eligible else 0)
