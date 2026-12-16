"""Reusable bounded Python reference plans for exact coordinate contraction.

Plans are in-process objects built from canonical SparseTensor patterns. They
are not a deserialization format or promises about interpreter memory/RSS.
"""
from dataclasses import dataclass
from struct import Struct

from .bounds import MAX_BITS, MAX_DIM, MAX_ENTRIES, budget, bounded_items, exact
from .sparse import SparseTensor, _contract_arguments

MAX_PLAN_BYTES = 16_000_000
_TERM = Struct('<III')
_COMPACT_TERM = Struct('<HHI')
_INDEX = Struct('<I')


@dataclass(frozen=True)
class ProjectedContraction:
    """Only these requested coordinates were computed, including exact zeros."""

    shape: tuple
    coordinates: tuple
    values: tuple



@dataclass(frozen=True)
class _SelectedValuesPlan:
    """Scoped plan: only the input slots contributing to these outputs are read."""

    left_count: int
    right_count: int
    output_slots: int
    _left_indices: bytes
    _right_indices: bytes
    _terms: bytes
    _compact: bool

    @property
    def packed_payload_bytes(self):
        return len(self._left_indices) + len(self._right_indices) + len(self._terms)

    @property
    def referenced_input_counts(self):
        return len(self._left_indices) // _INDEX.size, len(self._right_indices) // _INDEX.size

    def execute(self, left_values, right_values, *, native=None):
        """Return exact values aligned to the original projected coordinates.

        Both inputs must be full immutable tuples of correct length. Unreferenced
        slots are neither read nor validated. Use the original plan's execute
        for global input validation. This is not a full contraction.

        An explicit NativeEngine may accelerate signed-word integers; unsupported
        libraries, word overflow, and other exact domains use the checked path.
        """
        if (type(left_values) is not tuple or type(right_values) is not tuple
                or len(left_values) != self.left_count
                or len(right_values) != self.right_count):
            raise ValueError('selected values require immutable tuples of the fixed lengths')

        if (native is not None and native._projected_terms_i64 is not None
                and self._terms):
            def gather_words(values, packed):
                return [values[i] for (i,) in _INDEX.iter_unpack(packed)]
            left = gather_words(left_values, self._left_indices)
            right = gather_words(right_values, self._right_indices)
            if (all(type(v) is int for v in left)
                    and all(type(v) is int for v in right)):
                result = native._run_projected_terms(
                    self._terms, self._compact, left, right, self.output_slots)
                if result is not None:
                    return result
            del left, right

        def gather(values, packed):
            out = []
            bits = 0
            integers = True
            for (i,) in _INDEX.iter_unpack(packed):
                value = values[i]
                if type(value) is int:
                    width = value.bit_length()
                    if width > MAX_BITS:
                        raise ValueError('coefficient bit budget exceeded')
                    if width > bits:
                        bits = width
                else:
                    value = exact(value)
                    integers = False
                out.append(value)
            return out, bits, integers

        left, left_bits, all_left_int = gather(left_values, self._left_indices)
        right, right_bits, all_right_int = gather(right_values, self._right_indices)
        term_struct = _COMPACT_TERM if self._compact else _TERM
        terms = len(self._terms) // term_struct.size
        integer_safe = (all_left_int and all_right_int
                        and left_bits + right_bits
                        + max(0, terms - 1).bit_length() <= MAX_BITS)
        # Query admission already enforces output_slots <= max_output_entries.
        # Each entry occupies its final slot; zeros do not need removal.
        output = [0] * self.output_slots
        if integer_safe:
            for i, j, slot in term_struct.iter_unpack(self._terms):
                output[slot] += left[i] * right[j]
        else:
            for i, j, slot in term_struct.iter_unpack(self._terms):
                x, y = left[i], right[j]
                if x and y:
                    output[slot] = exact(output[slot] + exact(x*y))
        return tuple(output)

class _PackedSelectedBuilder:
    """Stream local slot indices without retaining a parent term stream."""

    def __init__(self, byte_cap, *, compact=True):
        self.byte_cap = byte_cap
        self.compact = compact
        self.left_map, self.right_map = {}, {}
        self.left_indices, self.right_indices, self.terms = bytearray(), bytearray(), bytearray()

    def append(self, i, j, slot):
        left = self.left_map.get(i)
        right = self.right_map.get(j)
        new_left, new_right = left is None, right is None
        if new_left:
            left = len(self.left_map)
        if new_right:
            right = len(self.right_map)
        narrow = self.compact and max(left, right) < (1 << 16)
        resize = self.compact and not narrow
        term_struct = _COMPACT_TERM if narrow else _TERM
        count = len(self.terms) // (_COMPACT_TERM.size if self.compact else _TERM.size)
        if ((count+1)*term_struct.size + len(self.left_indices) + len(self.right_indices)
                + _INDEX.size*(new_left + new_right) > self.byte_cap):
            raise ValueError('selected-values packed byte budget exceeded')
        if resize:
            # Backward expansion preserves all not-yet-read compact records.
            self.terms.extend(bytes(count*(_TERM.size-_COMPACT_TERM.size)))
            for k in range(count-1, -1, -1):
                row = _COMPACT_TERM.unpack_from(self.terms, k*_COMPACT_TERM.size)
                _TERM.pack_into(self.terms, k*_TERM.size, *row)
            self.compact = False
        if new_left:
            self.left_map[i] = left
            self.left_indices.extend(_INDEX.pack(i))
        if new_right:
            self.right_map[j] = right
            self.right_indices.extend(_INDEX.pack(j))
        self.terms.extend(term_struct.pack(left, right, slot))

    def freeze(self, left_count, right_count, output_slots):
        return _SelectedValuesPlan(left_count, right_count, output_slots,
                                   bytes(self.left_indices), bytes(self.right_indices),
                                   bytes(self.terms), self.compact)


@dataclass(frozen=True)
class _CoordinateContractionPlan:
    shape: tuple
    left_count: int
    right_count: int
    output_slots: int
    max_output_entries: int
    projected: bool
    _terms: bytes
    _coordinates: bytes

    @property
    def terms(self):
        return len(self._terms) // _TERM.size

    @property
    def packed_payload_bytes(self):
        """Packed index bytes only; excludes Python overhead and temporaries."""
        return len(self._terms) + len(self._coordinates)

    def selected_values_plan(self, *, max_plan_bytes=MAX_PLAN_BYTES):
        """Build a projected values-only view with scoped input validation.

        This separate view owns a packed remapped term stream and packed
        referenced-slot indices. The compact stream uses 16-bit local slots
        when representable; source indices and result slots stay 32-bit.
        The given cap counts that exact payload only;
        it does not include this parent plan, temporary objects, or RSS.
        """
        if not self.projected:
            raise ValueError('selected-values view requires a projected plan')
        byte_cap = budget(max_plan_bytes, MAX_PLAN_BYTES)
        compact = (min(self.left_count, self.terms) <= 1 << 16
                   and min(self.right_count, self.terms) <= 1 << 16)
        term_struct = _COMPACT_TERM if compact else _TERM
        term_bytes = self.terms * term_struct.size
        if term_bytes > byte_cap:
            raise ValueError('selected-values packed byte budget exceeded')
        left_map, right_map = {}, {}
        left_indices, right_indices, remapped = bytearray(), bytearray(), bytearray()

        def remap(index, mapping, indices):
            slot = mapping.get(index)
            if slot is None:
                if term_bytes + len(left_indices) + len(right_indices) + _INDEX.size > byte_cap:
                    raise ValueError('selected-values packed byte budget exceeded')
                slot = len(mapping)
                mapping[index] = slot
                indices.extend(_INDEX.pack(index))
            return slot

        for i, j, slot in _TERM.iter_unpack(self._terms):
            remapped.extend(term_struct.pack(remap(i, left_map, left_indices),
                                             remap(j, right_map, right_indices), slot))
        return _SelectedValuesPlan(self.left_count, self.right_count, self.output_slots,
                                   bytes(left_indices), bytes(right_indices), bytes(remapped), compact)

    def execute(self, left_values, right_values):
        """Fold admitted patterns with replacement values in prepared order.

        Supply values in each original tensor's canonical entries order.
        Zero is permitted; shape and coordinate patterns cannot change.
        Structural term budgets were charged even for future zero values.
        """
        left = tuple(map(exact, bounded_items(left_values, self.left_count)))
        right = tuple(map(exact, bounded_items(right_values, self.right_count)))
        if len(left) != self.left_count or len(right) != self.right_count:
            raise ValueError('replacement value count differs from fixed pattern')
        # For integers, absolute partial sums are bounded by T times the
        # largest absolute product. Use total terms as a conservative T.
        integer_safe = (all(type(v) is int for v in left)
                        and all(type(v) is int for v in right)
                        and max((v.bit_length() for v in left), default=0)
                        + max((v.bit_length() for v in right), default=0)
                        + max(0, self.terms - 1).bit_length() <= MAX_BITS)
        acc = {}
        for i, j, slot in _TERM.iter_unpack(self._terms):
            x, y = left[i], right[j]
            if not x or not y:
                continue
            prior = acc.get(slot, 0)
            value = prior + x*y if integer_safe else exact(prior + exact(x*y))
            if value:
                if slot not in acc and len(acc) >= self.max_output_entries:
                    raise ValueError('sparse output entry budget exceeded')
                acc[slot] = value
            else:
                acc.pop(slot, None)
        coordinates = Struct('<' + 'I'*len(self.shape))

        def key(slot):
            if not self.shape:
                return ()
            return coordinates.unpack_from(self._coordinates, slot * coordinates.size)

        if self.projected:
            slots = range(self.output_slots)
            return ProjectedContraction(self.shape, tuple(key(i) for i in slots),
                                        tuple(acc.get(i, 0) for i in slots))
        return SparseTensor(self.shape, ((key(i), value) for i, value in acc.items()))


def prepare_coordinate_contraction(
    left, right, axes_left, axes_right, *, output_coordinates=None,
    max_terms=1_000_000, max_prepare_work=2_000_000, max_plan_outputs=MAX_ENTRIES,
    max_output_entries=MAX_ENTRIES, max_plan_bytes=MAX_PLAN_BYTES,
):
    """Prepare a reusable, fused term stream for one exact sparse contraction.

    Output axes are uncontracted left axes, then uncontracted right axes, in
    natural order. Contracted axes pair in caller-specified order. Full mode
    preserves the reference's nonzero accumulator cap and exact checked folds.
    Preparation may be stricter than a one-off contraction: structural slots
    and terms are charged before any cancellations or replacement values.

    Projection requires sorted, unique output coordinates and returns only
    those values. Unrequested outputs incur no multiplication, accumulator,
    or coefficient check. That is not evidence that the full output fits.

    Work units count admitted pattern and query rows, plus joined pair visits
    (full mode) or membership lookups in the smaller group (projection); these are logical
    units, not a byte, bit-work, or wall-time cap. The exact packed payload
    cap does not cover the temporary dictionaries, values or objects.
    """
    return _prepare_coordinate_contraction(
        left, right, axes_left, axes_right, output_coordinates=output_coordinates,
        max_terms=max_terms, max_prepare_work=max_prepare_work, max_plan_outputs=max_plan_outputs,
        max_output_entries=max_output_entries, max_plan_bytes=max_plan_bytes, selected_only=False)


def prepare_coordinate_selected_values(
    left, right, axes_left, axes_right, *, output_coordinates,
    max_terms=1_000_000, max_prepare_work=2_000_000, max_plan_outputs=MAX_ENTRIES,
    max_output_entries=MAX_ENTRIES, max_plan_bytes=MAX_PLAN_BYTES,
):
    """Prepare a scoped values-only projection without building a parent plan.

    The caller keeps its sorted, unique output coordinates; execute returns
    aligned values, including zeros. Only participating input slots are read or
    checked. This is not a full contraction or whole-input validation.
    Packed budget covers only remapped records and referenced source indices,
    with adaptive widening when a local index needs more than 16 bits.
    Work/count caps match the ordinary projector and are structural; allocation
    of temporary join/remap dictionaries, resizing and RSS is not byte-capped.
    """
    if output_coordinates is None:
        raise ValueError('selected values require output coordinates')
    return _prepare_coordinate_contraction(
        left, right, axes_left, axes_right, output_coordinates=output_coordinates,
        max_terms=max_terms, max_prepare_work=max_prepare_work, max_plan_outputs=max_plan_outputs,
        max_output_entries=max_output_entries, max_plan_bytes=max_plan_bytes, selected_only=True)


def _prepare_coordinate_contraction(
    left, right, axes_left, axes_right, *, output_coordinates, max_terms, max_prepare_work,
    max_plan_outputs, max_output_entries, max_plan_bytes, selected_only,
):
    aa, ba, fa, fb, shape, term_cap, live_cap = _contract_arguments(
        left, right, axes_left, axes_right, max_terms, max_output_entries)
    work_cap = budget(max_prepare_work)
    slot_cap = budget(max_plan_outputs, MAX_ENTRIES)
    byte_cap = budget(max_plan_bytes, MAX_PLAN_BYTES)
    projected = output_coordinates is not None
    work = len(left.entries) + len(right.entries)
    if work > work_cap:
        raise ValueError('coordinate plan preparation work exceeded')
    key_struct = Struct('<' + 'I'*len(shape))
    key_bytes = bytearray()
    term_bytes = bytearray()
    output_slots = {}
    queries = {}
    builder = _PackedSelectedBuilder(byte_cap) if selected_only else None
    selected_slots = selected_terms = 0

    def add_slot(key):
        slot = output_slots.get(key)
        if slot is not None:
            return slot
        if len(output_slots) >= slot_cap:
            raise ValueError('coordinate plan output slot budget exceeded')
        if len(key_bytes) + len(term_bytes) + key_struct.size > byte_cap:
            raise ValueError('coordinate plan packed byte budget exceeded')
        slot = len(output_slots)
        output_slots[key] = slot
        key_bytes.extend(key_struct.pack(*key))
        return slot

    if projected:
        previous = None
        for raw in bounded_items(output_coordinates, min(slot_cap, live_cap, work_cap-work)):
            key = tuple(bounded_items(raw, len(shape)))
            if (len(key) != len(shape)
                    or any(type(i) is not int or not 0 <= i < n
                           for i, n in zip(key, shape, strict=True))
                    or (previous is not None and key <= previous)):
                raise ValueError('projected coordinates must be valid, sorted and unique')
            previous = key
            if selected_only:
                slot = selected_slots
                selected_slots += 1
            else:
                slot = add_slot(key)
            queries.setdefault(key[:len(fa)], {})[key[len(fa):]] = slot
            work += 1

    def choose(key, axes):
        return tuple(key[i] for i in axes)

    grouped = {}
    for j, (key, _) in enumerate(right.entries):
        group = grouped.setdefault(choose(key, ba), {})
        # Contracted and free coordinates jointly identify the original key.
        group[choose(key, fb)] = j

    def add_term(i, j, slot):
        nonlocal selected_terms
        if builder is not None:
            if selected_terms >= term_cap:
                raise ValueError('coordinate plan term budget exceeded')
            builder.append(i, j, slot)
            selected_terms += 1
            return
        if len(term_bytes) // _TERM.size >= term_cap:
            raise ValueError('coordinate plan term budget exceeded')
        if len(key_bytes) + len(term_bytes) + _TERM.size > byte_cap:
            raise ValueError('coordinate plan packed byte budget exceeded')
        term_bytes.extend(_TERM.pack(i, j, slot))

    for i, (key, _) in enumerate(left.entries):
        group = grouped.get(choose(key, aa))
        if not group:
            continue
        prefix = choose(key, fa)
        if projected:
            selected = queries.get(prefix)
            if not selected:
                continue
            work += min(len(selected), len(group))
            if work > work_cap:
                raise ValueError('coordinate plan preparation work exceeded')
            if len(selected) <= len(group):
                for suffix, slot in selected.items():
                    j = group.get(suffix)
                    if j is not None:
                        add_term(i, j, slot)
            else:
                for suffix, j in group.items():
                    slot = selected.get(suffix)
                    if slot is not None:
                        add_term(i, j, slot)
        else:
            work += len(group)
            if work > work_cap:
                raise ValueError('coordinate plan preparation work exceeded')
            for suffix, j in group.items():
                add_term(i, j, add_slot(prefix + suffix))

    if builder is not None:
        return builder.freeze(len(left.entries), len(right.entries), selected_slots)
    return _CoordinateContractionPlan(shape, len(left.entries), len(right.entries),
                                      len(output_slots), live_cap, projected,
                                      bytes(term_bytes), bytes(key_bytes))


def prepare_canonical_coordinate_matmul(
    left_shape, right_shape, left_coordinates, right_coordinates, *, output_coordinates,
    max_terms=1_000_000, max_prepare_work=2_000_000, max_plan_outputs=MAX_ENTRIES,
    max_plan_bytes=MAX_PLAN_BYTES,
):
    """Prepare a scoped values-only projection of a matrix product.

    Canonical shapes and coordinate lists must be exact tuples. All indices
    are zero-based; coordinates are strictly increasing in row-major order.
    Replacement values are full tuples in the corresponding input order.
    Only participating values are validated at execution. The caller retains
    its requested coordinates; this is not full-matrix multiplication.
    Preparation charges each input/query row and each inspected index in the
    smaller of its row/column supports. Packed bytes exclude Python/RSS.
    """
    for shape in (left_shape,right_shape):
        if (type(shape) is not tuple or len(shape)!=2
                or any(type(n) is not int or not 1<=n<=MAX_DIM for n in shape)):
            raise ValueError('canonical matmul requires bounded matrix shape tuples')
    if left_shape[1]!=right_shape[0]:
        raise ValueError('incompatible matrix dimensions')
    terms_cap=budget(max_terms)
    work_cap=budget(max_prepare_work)
    output_cap=budget(max_plan_outputs,MAX_ENTRIES)
    packed_cap=budget(max_plan_bytes,MAX_PLAN_BYTES)
    for coordinates,cap in ((left_coordinates,MAX_ENTRIES),(right_coordinates,MAX_ENTRIES),
                            (output_coordinates,output_cap)):
        if type(coordinates) is not tuple or len(coordinates)>cap:
            raise ValueError('canonical matmul requires bounded coordinate tuples')
    work=len(left_coordinates)+len(right_coordinates)+len(output_coordinates)
    if work>work_cap:
        raise ValueError('canonical matmul preparation work exceeded')

    def checked(coordinates,shape):
        previous=None
        for key in coordinates:
            if (type(key) is not tuple or len(key)!=2
                    or type(key[0]) is not int or type(key[1]) is not int
                    or not 0<=key[0]<shape[0] or not 0<=key[1]<shape[1]
                    or (previous is not None and key<=previous)):
                raise ValueError('canonical matmul coordinates must be sorted, unique and in range')
            previous=key
            yield key

    rows,columns={},{}
    for slot,(i,k) in enumerate(checked(left_coordinates,left_shape)):
        rows.setdefault(i,{})[k]=slot
    for slot,(k,j) in enumerate(checked(right_coordinates,right_shape)):
        columns.setdefault(j,{})[k]=slot

    packed=_PackedSelectedBuilder(packed_cap)
    empty={}
    terms=0
    for slot,(i,j) in enumerate(checked(output_coordinates,(left_shape[0],right_shape[1]))):
        a,b=rows.get(i,empty),columns.get(j,empty)
        work+=min(len(a),len(b))
        if work>work_cap:
            raise ValueError('canonical matmul preparation work exceeded')
        # Both maps insert inner k in ascending order, regardless of which
        # support is smaller. Preserve the checked per-output fold order.
        left_smaller=len(a)<=len(b)
        for k,pos in (a if left_smaller else b).items():
            other=(b if left_smaller else a).get(k)
            if other is None:
                continue
            if terms>=terms_cap:
                raise ValueError('canonical matmul term budget exceeded')
            if left_smaller:
                packed.append(pos,other,slot)
            else:
                packed.append(other,pos,slot)
            terms+=1
    return packed.freeze(len(left_coordinates),len(right_coordinates),len(output_coordinates))
