"""Bounded sparse restriction certificates and strict JSON ingress.

Independent of native execution. Coordinate data are canonical, row-major
lexicographically sorted, nonzero and duplicate-free. No dense tensor allocation.
"""
import json
from fractions import Fraction
from itertools import combinations, product
from math import gcd, isqrt, prod
from .finite_certificates import _field, _log_error_upper, _q, _reduce

MAX_DIM = 10**9
MAX_STORED = 4096
MAX_WORK = 65536
MAX_JSON = 131072
MAX_DEPTH = 12


def _shape(shape):
    if type(shape) not in (tuple,list) or not 1 <= len(shape) <= 6 or any(type(d) is not int or not 1 <= d <= MAX_DIM for d in shape):
        raise ValueError('invalid sparse shape')
    return tuple(shape)


def _coeff(value, prime):
    if prime is None:
        v = _q(value)
    else:
        if type(value) is not int or not 0 <= value < prime:
            raise ValueError('noncanonical field coefficient')
        v = value
    if not v:
        raise ValueError('explicit sparse zero')
    return v


def _entries(shape, entries, prime):
    if type(entries) not in (list,tuple) or len(entries) > MAX_STORED:
        raise ValueError('sparse entry count exceeded')
    result = {}
    previous = None
    for row in entries:
        if type(row) not in (list,tuple) or len(row) != 2:
            raise ValueError('invalid sparse entry')
        ix,value = row
        if type(ix) not in (list,tuple) or len(ix) != len(shape) or any(type(i) is not int or not 0 <= i < d for i,d in zip(ix,shape)):
            raise ValueError('invalid coordinate')
        ix = tuple(ix)
        if previous is not None and ix <= previous:
            raise ValueError('unsorted or duplicate coordinates')
        previous = ix
        result[ix] = _coeff(value,prime)
    return result


def verify_sparse_restriction(source_shape, source, target_shape, target, maps, *, prime=None):
    """Check all output coefficients, including implicit zero coordinates.

    Maps have shape (target dimension, source dimension); entries are
    ((out,in), nonzero coefficient). Work preflight counts expanded paths.
    Exceeding any budget raises, never returns mathematical false.
    """
    s,t = _shape(source_shape),_shape(target_shape)
    _field(prime)
    if len(s) != len(t) or type(maps) not in (tuple,list) or len(maps) != len(s):
        raise ValueError('one sparse map per leg required')
    blocks = (source,target,*maps)
    if any(type(x) not in (tuple,list) for x in blocks) or sum(map(len,blocks)) > MAX_STORED:
        raise ValueError('aggregate input entry budget exceeded')
    a = _entries(s,source,prime)
    b = _entries(t,target,prime)
    indexed = []
    for n,m,block in zip(s,t,maps):
        by_input = {}
        for (out,inp),v in _entries((m,n),block,prime).items():
            by_input.setdefault(inp,[]).append((out,v))
        indexed.append(by_input)
    work = len(a)*len(s)
    for ix in a:
        work += prod(len(index.get(i,())) for index,i in zip(indexed,ix))*(len(s)+1)
        if work > MAX_WORK:
            raise ValueError('sparse expansion work exceeded')
    acc = {}
    for ix,value in a.items():
        choices = [index.get(i,()) for index,i in zip(indexed,ix)]
        for path in product(*choices):
            out = tuple(j for j,_ in path)
            v = value
            for _,factor in path:
                v = _reduce(v*factor,prime)
            v = _reduce(acc.get(out,0)+v,prime)
            if v:
                if out not in acc and len(acc) >= MAX_STORED:
                    raise ValueError('sparse accumulator entry budget exceeded')
                acc[out] = v
            else:
                acc.pop(out,None)
    return acc == b


def _json_int(s):
    if len(s.lstrip('-')) > 78 or s == '-0':
        raise ValueError('noncanonical or oversized integer')
    value = int(s)
    if value.bit_length() > 256:
        raise ValueError('integer bit cap exceeded')
    return value


def _reject(_):
    raise ValueError('floating point and nonfinite JSON values forbidden')


def _object(pairs):
    out = {}
    for k,v in pairs:
        if k in out:
            raise ValueError('duplicate JSON key')
        out[k] = v
    return out


def _depth(text):
    depth = 0
    quoted = escaped = False
    for ch in text:
        if quoted:
            if escaped:
                escaped = False
            elif ch == chr(92):
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
        elif ch in '[{':
            depth += 1
            if depth > MAX_DEPTH:
                raise ValueError('JSON nesting budget exceeded')
        elif ch in ']}':
            depth -= 1
            if depth < 0:
                raise ValueError('invalid JSON nesting')


def _wire_coefficient(v, prime):
    if prime is None and type(v) is list:
        if len(v) != 2 or any(type(x) is not int for x in v):
            raise ValueError('invalid rational pair')
        n,d = v
        if d <= 1 or gcd(n,d) != 1:
            raise ValueError('noncanonical rational pair')
        v = Fraction(n,d)
    if type(v) not in (int,Fraction):
        raise ValueError('invalid wire coefficient')
    return v


def _wire_shared_cut_bound(obj, common):
    fields = {'legs', 'factors', 'z', 'g', 'e', 'cut', 'b', 'q', 'epsilon'}
    if set(obj) != common | fields or obj['prime'] is not None:
        raise ValueError('unsupported rational shared-index schema')
    factors = obj['factors']
    if (type(factors) is not list or len(factors) > 16
            or any(type(f) is not list or len(f) != 2 or type(f[0]) is not list
                   for f in factors)):
        raise ValueError('invalid wire shared factors')
    blocks = [obj[k] for k in ('z', 'g', 'e')]
    if any(type(x) is not list for x in blocks) or sum(map(len, blocks)) > MAX_STORED:
        raise ValueError('aggregate wire entry budget exceeded')
    if type(obj['cut']) is not list:
        raise ValueError('invalid wire cut')
    return sparse_two_error_cut_bound(
        obj['legs'], [(tuple(incident), d) for incident, d in factors],
        *(_wire_entries(block, None) for block in blocks), tuple(obj['cut']),
        b=obj['b'], q=obj['q'], epsilon=_wire_coefficient(obj['epsilon'], None))


def _wire_entries(entries, prime):
    if type(entries) is not list or len(entries) > MAX_STORED:
        raise ValueError('invalid wire entries')
    out = []
    for row in entries:
        if type(row) is not list or len(row) != 2:
            raise ValueError('invalid wire entry')
        ix,v = row
        v = _wire_coefficient(v, prime)
        out.append((ix,v))
    return out


def verify_sparse_json(payload):
    """Version 1 sparse restriction, decomposition or shared-index cut bound.

    Prime null denotes Q. Rational nonintegers use reduced [numerator,
    denominator] pairs with positive denominator > 1. No unknown fields,
    duplicate keys, implicit coercions, floating point or executable input.
    """
    if type(payload) is not bytes or len(payload) > MAX_JSON:
        raise ValueError('JSON byte budget or type exceeded')
    text = payload.decode('ascii')
    _depth(text)
    obj = json.loads(text,parse_int=_json_int,parse_float=_reject,
                     parse_constant=_reject,object_pairs_hook=_object)
    common = {'version','kind','prime'}
    if type(obj) is not dict or not common.issubset(obj) or type(obj['version']) is not int or obj['version'] != 1:
        raise ValueError('unsupported certificate schema')
    p = obj['prime']
    _field(p)
    if obj['kind'] == 'sparse_shared_index_cut_bound':
        return _wire_shared_cut_bound(obj, common)
    if obj['kind'] == 'sparse_decomposition':
        if set(obj) != common | {'shape','target','terms'}:
            raise ValueError('unsupported decomposition schema')
        shape = _shape(obj['shape'])
        terms, target = obj['terms'], obj['target']
        if type(terms) is not list or len(terms) > MAX_STORED or type(target) is not list or len(target) > MAX_STORED:
            raise ValueError('invalid wire term or target count')
        count = len(target)
        parsed = []
        for term in terms:
            if type(term) is not list or len(term) != len(shape) or any(type(v) is not list for v in term):
                raise ValueError('invalid wire sparse term')
            count += sum(map(len,term))
            if count > MAX_STORED:
                raise ValueError('aggregate wire entry budget exceeded')
            parsed.append(tuple(_wire_entries(v,p) for v in term))
        return verify_sparse_decomposition(shape,_wire_entries(target,p),parsed,prime=p)
    if obj['kind'] != 'sparse_restriction' or set(obj) != common | {'source_shape','source','target_shape','target','maps'}:
        raise ValueError('unsupported restriction schema')
    s,t = _shape(obj['source_shape']),_shape(obj['target_shape'])
    maps = obj['maps']
    if type(maps) is not list or len(maps) != len(s) or len(s) != len(t):
        raise ValueError('invalid wire map count')
    blocks = (obj['source'],obj['target'],*maps)
    if any(type(x) is not list for x in blocks) or sum(map(len,blocks)) > MAX_STORED:
        raise ValueError('aggregate wire entry budget exceeded')
    return verify_sparse_restriction(s,_wire_entries(obj['source'],p),
                                     t,_wire_entries(obj['target'],p),
                                     [_wire_entries(m,p) for m in maps],prime=p)


def encode_sparse_restriction_json(source_shape, source, target_shape, target,
                                   maps, *, prime=None):
    """Emit deterministic version-1 JSON only for an exactly verified witness.

    Storage limits are applied before materializing the encoded entries.
    The public decoder independently replays the emitted bytes; a false
    witness raises instead of producing a purported certificate.
    """
    s, t = _shape(source_shape), _shape(target_shape)
    _field(prime)
    if len(s) != len(t) or type(maps) not in (tuple, list) or len(maps) != len(s):
        raise ValueError('one sparse map per leg required')
    blocks = (source, target, *maps)
    if (any(type(x) not in (tuple, list) for x in blocks)
            or sum(map(len, blocks)) > MAX_STORED):
        raise ValueError('aggregate input entry budget exceeded')

    def encode_entries(shape, block):
        encoded = []
        for coordinate, value in _entries(shape, block, prime).items():
            if isinstance(value, Fraction):
                value = (value.numerator if value.denominator == 1
                         else [value.numerator, value.denominator])
            encoded.append([coordinate, value])
        return encoded

    obj = dict(version=1, kind='sparse_restriction', prime=prime,
               source_shape=s, source=encode_entries(s, source),
               target_shape=t, target=encode_entries(t, target),
               maps=[encode_entries((m, n), block)
                     for n, m, block in zip(s, t, maps)])
    payload = json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('ascii')
    if verify_sparse_json(payload) is not True:
        raise ValueError('false sparse restriction witness')
    return payload


def discover_coordinate_subrank(shape, source, dimension, *, prime=None,
                                candidate_budget=4096, work_budget=MAX_WORK):
    """Bounded induced-diagonal search, not general subrank optimization.

    Choose support entries with distinct coordinates on each leg. Reject
    any off-diagonal support in the induced coordinate box. Normalize
    diagonal weights by invertible scaling on leg zero. A found map is
    replayed through the independent sparse restriction verifier.
    """
    shape = _shape(shape)
    _field(prime)
    legs = len(shape)
    if legs < 2 or type(dimension) is not int or not 1 <= dimension <= min(min(shape),16):
        raise ValueError('unsupported diagonal dimension')
    if type(candidate_budget) is not int or not 0 <= candidate_budget <= 4096:
        raise ValueError('invalid candidate budget')
    if type(work_budget) is not int or not 0 <= work_budget <= MAX_WORK:
        raise ValueError('invalid work budget')
    a = _entries(shape,source,prime)
    if len(a)+dimension*(legs+1) > MAX_STORED:
        raise ValueError('aggregate witness storage exceeded')
    examined = work = 0
    candidate_cost = (len(a)+dimension)*(legs+1)
    replay_cost = len(a)*(2*legs+1)
    for selected in combinations(a,dimension):
        if examined >= candidate_budget or work+candidate_cost+replay_cost > work_budget:
            return {'status':'exhausted','examined':examined,'work':work}
        examined += 1
        work += candidate_cost
        lookup = [{ix[i]:j for j,ix in enumerate(selected)} for i in range(legs)]
        if any(len(index) != dimension for index in lookup):
            continue
        valid = True
        for ix in a:
            labels = [index.get(v) for index,v in zip(lookup,ix)]
            if None not in labels and len(set(labels)) != 1:
                valid = False
                break
        if not valid:
            continue
        maps = []
        for i in range(legs):
            block = []
            for j,ix in enumerate(selected):
                weight = 1
                if i == 0:
                    weight = _q(1/a[ix]) if prime is None else pow(a[ix],-1,prime)
                block.append(((j,ix[i]),weight))
            maps.append(tuple(block))
        target_shape = (dimension,)*legs
        target = tuple(((j,)*legs,1) for j in range(dimension))
        if not verify_sparse_restriction(shape,source,target_shape,target,maps,prime=prime):
            raise ArithmeticError('coordinate discovery replay mismatch')
        return {'status':'found','examined':examined,'work':work+replay_cost,
                'dimension':dimension,'maps':tuple(maps)}
    return {'status':'no_coordinate_witness','examined':examined,'work':work}


def verify_sparse_decomposition(shape, target, terms, *, prime=None):
    """Verify a sparse sum of rank-one products without densifying.

    Each term is a sequence of sparse one-dimensional coordinate vectors.
    Input, expansion, intermediate accumulator and coefficient limits are
    the same as for sparse restrictions.
    """
    shape = _shape(shape)
    _field(prime)
    if type(terms) not in (tuple,list) or len(terms) > MAX_STORED:
        raise ValueError('invalid term count')
    if type(target) not in (tuple,list) or len(target) > MAX_STORED:
        raise ValueError('invalid target entry count')
    count = len(target)
    # Charge structural term visits as well as stored coefficients.
    work = len(terms)*(len(shape)+1)
    checked = []
    for term in terms:
        if type(term) not in (tuple,list) or len(term) != len(shape):
            raise ValueError('one sparse vector per leg required')
        if any(type(v) not in (tuple,list) for v in term):
            raise ValueError('invalid sparse vector')
        count += sum(map(len,term))
        if count > MAX_STORED:
            raise ValueError('aggregate decomposition input budget exceeded')
        work += prod(map(len,term))*(len(shape)+1)
        if work > MAX_WORK:
            raise ValueError('decomposition expansion work exceeded')
        checked.append(tuple(_entries((d,),v,prime) for d,v in zip(shape,term)))
    b = _entries(shape,target,prime)
    acc = {}
    for term in checked:
        for path in product(*(v.items() for v in term)):
            ix = tuple(coord[0] for coord,_ in path)
            v = 1
            for _,factor in path:
                v = _reduce(v*factor,prime)
            v = _reduce(acc.get(ix,0)+v,prime)
            if v:
                if ix not in acc and len(acc) >= MAX_STORED:
                    raise ValueError('decomposition accumulator budget exceeded')
                acc[ix] = v
            else:
                acc.pop(ix,None)
    return acc == b


def _check_cut(cut, legs):
    if (type(cut) is not tuple or not 1 <= len(cut) < legs
            or any(type(i) is not int or not 0 <= i < legs for i in cut)
            or len(set(cut)) != len(cut)):
        raise ValueError('invalid bipartition')


def sparse_flattening_rank(shape, entries, cut, *, prime=None):
    """Return exact rank across a nontrivial cut without dense allocation.

    Accepts canonical sparse tensor entries over Q or a bounded prime field.
    The input support and live elimination support are each capped by
    MAX_STORED. MAX_WORK caps pivot searches and elimination updates.
    Exceeding any bound raises ValueError without returning a partial rank.
    """
    shape = _shape(shape)
    _field(prime)
    _check_cut(cut, len(shape))
    return len(_sparse_pivot_profile(shape, _entries(shape, entries, prime),
                                     tuple(sorted(cut)), prime))


def _sparse_pivot_profile(shape, entries, left, prime, stop_at=None):
    """Retain the original row and leading column of each independent row."""
    right = tuple(i for i in range(len(shape)) if i not in left)
    rows = {}
    for ix, value in entries.items():
        row = tuple(ix[i] for i in left)
        col = tuple(ix[i] for i in right)
        rows.setdefault(row, {})[col] = value

    live = len(entries)
    work = len(entries) * len(shape)
    basis = {}
    profile = []
    for row_key in sorted(rows):
        row = rows.pop(row_key)
        while row:
            work += len(row)
            if work > MAX_WORK:
                raise ValueError('sparse elimination work exceeded')
            col = min(row)
            pivot = basis.get(col)
            if pivot is None:
                basis[col] = row
                profile.append((row_key, col))
                if len(profile) == stop_at:
                    return profile
                break
            work += len(pivot)
            if work > MAX_WORK:
                raise ValueError('sparse elimination work exceeded')
            if prime is None:
                factor = _reduce(row[col] / pivot[col], None)
            else:
                factor = row[col] * pow(pivot[col], -1, prime) % prime
            # The leading entry vanishes exactly. Remove it first so peak
            # support is measured after this known cancellation.
            del row[col]
            live -= 1
            for key, value in pivot.items():
                if key == col:
                    continue
                was_present = key in row
                reduced = _reduce(row.get(key, 0) - _reduce(factor * value, prime), prime)
                if reduced:
                    if not was_present:
                        if live == MAX_STORED:
                            raise ValueError('sparse elimination storage exceeded')
                        live += 1
                    row[key] = reduced
                elif was_present:
                    del row[key]
                    live -= 1
    return profile


def discover_matrix_subrank(shape, source, dimension, *, prime=None):
    """Find a bounded, replayed linear restriction of a matrix to I_dimension.

    The first independent original rows and their pivots select an invertible
    minor. Applying its inverse on the left and projecting on the right
    gives the witness. Can mix coordinates; not a higher-order tensor search.
    If bounded elimination completes below dimension, report exact matrix
    rank. Malformed input or exceeded proof budgets raise ValueError.
    """
    shape = _shape(shape)
    _field(prime)
    if (len(shape) != 2 or type(dimension) is not int
            or not 1 <= dimension <= min(min(shape), 16)):
        raise ValueError('unsupported matrix diagonal dimension')
    entries = _entries(shape, source, prime)
    profile = _sparse_pivot_profile(shape, entries, (0,), prime, stop_at=dimension)
    if len(profile) < dimension:
        return {'status': 'insufficient_rank', 'rank': len(profile)}

    rows = tuple(row[0] for row, _ in profile)
    cols = tuple(col[0] for _, col in profile)
    augmented = [
        [entries.get((i, j), 0) for j in cols]
        + [int(k == r) for k in range(dimension)]
        for r, i in enumerate(rows)
    ]
    for p in range(dimension):
        # The selected original minor has nonsingular leading subminors by
        # construction: its top-left k block gained a pivot at step k.
        value = augmented[p][p]
        if not value:
            raise ArithmeticError('matrix witness minor has a zero pivot')
        inv = _q(1 / value) if prime is None else pow(value, -1, prime)
        augmented[p] = [_reduce(v * inv, prime) for v in augmented[p]]
        for k, row in enumerate(augmented):
            if k != p and row[p]:
                factor = row[p]
                augmented[k] = [
                    _reduce(v - _reduce(factor * w, prime), prime)
                    for v, w in zip(row, augmented[p])
                ]

    left = tuple(sorted(((out, src), v)
                        for out, row in enumerate(augmented)
                        for src, v in zip(rows, row[dimension:]) if v))
    right = tuple(((out, src), 1) for out, src in enumerate(cols))
    maps = (left, right)
    target = tuple(((i, i), 1) for i in range(dimension))
    if not verify_sparse_restriction(shape, source, (dimension,) * 2,
                                     target, maps, prime=prime):
        raise ArithmeticError('matrix subrank witness replay mismatch')
    return {'status': 'found', 'dimension': dimension, 'maps': maps}


def _det2(a, b, c, d, prime):
    return _reduce(_reduce(a * d, prime) - _reduce(b * c, prime), prime)


def _inverse_columns2(u, v, prime):
    """Exact inverse of the two-column matrix [u v]."""
    det = _det2(u[0], v[0], u[1], v[1], prime)
    inv = _q(1 / det) if prime is None else pow(det, -1, prime)
    return ((_reduce(v[1] * inv, prime), _reduce(-v[0] * inv, prime)),
            (_reduce(-u[1] * inv, prime), _reduce(u[0] * inv, prime)))


def _rank_one_factors2(matrix, prime):
    a, b, c, d = matrix
    if not any(matrix) or _det2(a, b, c, d, prime):
        return None
    u = (a, c) if a or c else (b, d)
    pivot_row = 0 if u[0] else 1
    row = matrix[2 * pivot_row:2 * pivot_row + 2]
    inv = _q(1 / u[pivot_row]) if prime is None else pow(u[pivot_row], -1, prime)
    return u, tuple(_reduce(v * inv, prime) for v in row)


def _rational_rank_one_directions(first, second):
    # Homogeneous det(s * first + t * second) = c*s² + b*s*t + a*t².
    c, a = _det2(*first, None), _det2(*second, None)
    a0, a1, a2, a3 = first
    b0, b1, b2, b3 = second
    b = _q(_q(_q(a0*b3) + _q(b0*a3)) - _q(_q(a1*b2) + _q(b1*a2)))
    if not a:
        if not b:
            # At most the direction at infinity unless the polynomial is
            # identically zero. In either case no certifying pair exists.
            return ()
        return ((1, _q(-c / b)), (0, 1))
    delta = _q(_q(b*b) - _q(4*_q(a*c)))
    if delta <= 0:
        return ()
    n, d = isqrt(delta.numerator), isqrt(delta.denominator)
    if n*n != delta.numerator or d*d != delta.denominator:
        return ()
    discriminant_root = Fraction(n, d)
    denominator = _q(2*a)
    return ((1, _q(_q(-b - discriminant_root) / denominator)),
            (1, _q(_q(-b + discriminant_root) / denominator)))


def discover_order3_subrank2(shape, source, *, prime=None, candidate_budget=256,
                             work_budget=MAX_WORK):
    """Search coordinate 2x2x2 blocks for a *mixed-map* diagonal witness.

    For each block, solve its determinant pencil over Q or enumerate
    projective directions over a prime field p <= 31. Two rank-one combinations
    whose left and right factors are each independent yield a witness.
    Empty slices and blocks missing a row or column are pruned on support:
    they cannot become the diagonal by invertible local maps. Candidate
    budget counts nonempty slice pairs within visited row/column pairs.
    Exhausting the restricted family never gives a tensor subrank upper
    bound. Budget exhaustion returns no map; proof budget errors fail shut.
    """
    shape = _shape(shape)
    _field(prime)
    if len(shape) != 3 or min(shape) < 2:
        raise ValueError('expected an order-three tensor with dimensions at least two')
    if prime is not None and prime > 31:
        raise ValueError('order-three search requires Q or a prime field p <= 31')
    if type(candidate_budget) is not int or not 0 <= candidate_budget <= MAX_STORED:
        raise ValueError('invalid candidate budget')
    if type(work_budget) is not int or not 0 <= work_budget <= MAX_WORK:
        raise ValueError('invalid work budget')
    entries = _entries(shape, source, prime)
    examined = work = row_column_pairs = empty_slice_pairs = support_rejected = 0

    def result(status, **extra):
        return {'status': status, 'examined': examined, 'work': work,
                'row_column_pairs': row_column_pairs,
                'empty_slice_pairs': empty_slice_pairs,
                'support_rejected': support_rejected, **extra}

    # Charge support scans, cell indexing and structural sort work.
    prep = len(entries) * (4 + 3 * len(entries).bit_length())
    if prep > work_budget:
        return result('exhausted')
    work += prep
    axes = tuple(sorted({ix[leg] for ix in entries}) for leg in range(3))
    if any(len(axis) < 2 for axis in axes):
        return result('no_block_witness')
    slices_by_cell = {}
    for i, j, k in entries:
        slices_by_cell.setdefault((i, j), []).append(k)
    total_slice_pairs = len(axes[2]) * (len(axes[2]) - 1) // 2
    directions = (tuple((1, t) for t in range(prime)) + ((0, 1),)
                  if prime is not None else ())
    # At most eight stored inputs inside a selected block, each mapping to
    # at most eight output paths; replay also scans all input support.
    replay = 3 * len(entries) + 8 * 8 * 4

    for rows in combinations(axes[0], 2):
        for cols in combinations(axes[1], 2):
            if work + 8 > work_budget:
                return result('exhausted')
            work += 8
            row_column_pairs += 1
            groups = tuple(slices_by_cell.get((i, j), ()) for i in rows for j in cols)
            length = sum(map(len, groups))
            # Charge before building and sorting the support union.
            gather = length * (1 + length.bit_length())
            if work + gather > work_budget:
                return result('exhausted')
            work += gather
            eligible = sorted({k for group in groups for k in group})
            empty_slice_pairs += total_slice_pairs - len(eligible) * (len(eligible) - 1) // 2

            for slices in combinations(eligible, 2):
                block_work = 24
                if examined >= candidate_budget or work + block_work > work_budget:
                    return result('exhausted')
                examined += 1
                work += block_work
                first, second = (
                    tuple(entries.get((i, j, k), 0) for i in rows for j in cols)
                    for k in slices
                )
                occupied = tuple(x or y for x, y in zip(first, second))
                if not ((occupied[0] or occupied[1]) and (occupied[2] or occupied[3])
                        and (occupied[0] or occupied[2]) and (occupied[1] or occupied[3])):
                    support_rejected += 1
                    continue
                rank_ones = []
                if prime is None:
                    if work + 64 > work_budget:
                        return result('exhausted')
                    work += 64
                    candidates = _rational_rank_one_directions(first, second)
                else:
                    candidates = directions
                for a, b in candidates:
                    if work + 32 > work_budget:
                        return result('exhausted')
                    work += 32
                    factors = _rank_one_factors2(
                        tuple(_reduce(_reduce(a*x, prime) + _reduce(b*y, prime), prime)
                              for x, y in zip(first, second)),
                        prime,
                    )
                    if factors is None:
                        continue
                    u, v = factors
                    for direction, up, vp in rank_ones:
                        if work + 16 > work_budget:
                            return result('exhausted')
                        work += 16
                        if not _det2(up[0], u[0], up[1], u[1], prime):
                            continue
                        if not _det2(vp[0], v[0], vp[1], v[1], prime):
                            continue
                        if work + 64 + replay > work_budget:
                            return result('exhausted')
                        work += 64 + replay
                        matrices = (_inverse_columns2(up, u, prime),
                                    _inverse_columns2(vp, v, prime),
                                    (direction, (a, b)))
                        maps = tuple(
                            tuple(((i, j), value)
                                  for i, row in enumerate(matrix)
                                  for j, value in zip(indices, row) if value)
                            for indices, matrix in zip((rows, cols, slices), matrices)
                        )
                        target = (((0, 0, 0), 1), ((1, 1, 1), 1))
                        if not verify_sparse_restriction(shape, source, (2, 2, 2),
                                                         target, maps, prime=prime):
                            raise ArithmeticError('order-three witness replay mismatch')
                        return result('found', dimension=2, maps=maps)
                    rank_ones.append(((a, b), u, v))
    return result('no_block_witness')


def _shared_index_admission(legs, factors):
    if type(legs) is not int or not 2 <= legs <= 6:
        raise ValueError('invalid leg count')
    if type(factors) not in (tuple, list) or len(factors) > 16:
        raise ValueError('invalid factor count')
    shape = [1] * legs
    for factor in factors:
        if type(factor) not in (tuple, list) or len(factor) != 2:
            raise ValueError('invalid shared factor')
        incident, cardinality = factor
        if (type(incident) is not tuple or not incident or len(incident) > legs
                or any(type(i) is not int or not 0 <= i < legs for i in incident)
                or tuple(sorted(set(incident))) != incident):
            raise ValueError('invalid incident legs')
        if type(cardinality) is not int or not 1 <= cardinality <= 16:
            raise ValueError('invalid shared cardinality')
        for i in incident:
            shape[i] *= cardinality
    shape = _shape(shape)
    support = prod(cardinality for _, cardinality in factors)
    if support > MAX_STORED:
        raise ValueError('shared-index support budget exceeded')
    visits = sum(len(incident)+1 for incident, _ in factors)
    # Include per-coordinate work and deterministic canonical sorting.
    if support * (legs * (1 + support.bit_length()) + visits) > MAX_WORK:
        raise ValueError('shared-index construction work exceeded')
    return shape, support


def sparse_shared_index_tensor(legs, factors):
    """Build the canonical shared-index product in sparse coordinates.

    Ordered factors are (sorted incident-leg tuple, cardinality).
    Each factor label determines one digit on each incident leg, with the
    last incident factor varying fastest. The map from label assignments
    to tensor coordinates is injective because every factor has a leg.
    """
    shape, _ = _shared_index_admission(legs, factors)
    return shape, _shared_index_entries(legs, factors)


def _shared_index_entries(legs, factors):
    entries = []
    for labels in product(*(range(cardinality) for _, cardinality in factors)):
        coordinates = [0] * legs
        for (incident, cardinality), label in zip(factors, labels):
            for i in incident:
                coordinates[i] = coordinates[i] * cardinality + label
        entries.append((tuple(coordinates), 1))
    return tuple(sorted(entries))


def _two_error_parameters(b, q, epsilon):
    if (type(b) is not int or type(q) is not int
            or not 0 <= b <= 255 or not 1 <= q <= 255):
        raise ValueError('invalid dyadic exponents')
    eps = _q(epsilon)
    if not 0 <= eps < 1:
        raise ValueError('invalid relative error')
    return eps


def verify_sparse_two_error(shape, y, z, g, e, *, b, q, epsilon):
    """Check finite rational two-error hypotheses across all coordinates.

    Missing entries are exactly zero. Badly formed or out-of-budget inputs
    raise; algebraically invalid witnesses return False.
    """
    shape = _shape(shape)
    eps = _two_error_parameters(b, q, epsilon)
    blocks = (y, z, g, e)
    if (any(type(block) not in (tuple, list) for block in blocks)
            or sum(map(len, blocks)) > MAX_STORED):
        raise ValueError('aggregate two-error entry budget exceeded')
    y, z, g, e = (_entries(shape, block, None) for block in blocks)
    if any((1 << b) % v.denominator for v in z.values()):
        return False
    if any(v.denominator != 1 or v.numerator % (1 << q) for v in g.values()):
        return False
    for coordinate in sorted(y.keys() | z.keys() | g.keys() | e.keys()):
        value = _q(_q(z.get(coordinate, 0) + g.get(coordinate, 0)) + e.get(coordinate, 0))
        if y.get(coordinate, 0) != value:
            return False

    def squared_norm(entries):
        total = Fraction(0)
        for value in entries.values():
            total = _q(total + _q(value * value))
        return total

    return squared_norm(e) <= _q(_q(eps * eps) * squared_norm(y))


def sparse_two_error_cut_bound(legs, factors, z, g, e, cut, *, b, q, epsilon):
    """Verify the finite shared-index cut-rank bound without dense allocation.

    The expected source rank from crossing factors is cross-checked with
    sparse elimination. The observed cut rank is independently measured
    by elimination on z, not computed from the bound or from factor labels.
    """
    shape, support = _shared_index_admission(legs, factors)
    blocks = (z, g, e)
    if (any(type(block) not in (tuple, list) for block in blocks)
            or support + sum(map(len, blocks)) > MAX_STORED):
        raise ValueError('aggregate two-error entry budget exceeded')
    _check_cut(cut, legs)
    eps = _two_error_parameters(b, q, epsilon)
    y = _shared_index_entries(legs, factors)
    if not verify_sparse_two_error(shape, y, z, g, e, b=b, q=q, epsilon=eps):
        return None
    rank = sparse_flattening_rank(shape, y, cut)
    cut_set = set(cut)
    crossing = prod(d for incident, d in factors
                    if cut_set.intersection(incident) and not cut_set.issuperset(incident))
    if rank != crossing:
        raise ArithmeticError('shared-index cut rank mismatch')
    squared = eps * eps
    log_upper = _log_error_upper(squared)
    lower = max(Fraction(0), (1 - squared) * rank * (q - log_upper) / (q + b))
    rank_lower = -(-lower.numerator // lower.denominator)
    observed = sparse_flattening_rank(shape, z, cut)
    if observed < rank_lower:
        raise ArithmeticError('finite rank theorem inconsistency')
    return {'source_rank': rank, 'log_upper': log_upper,
            'rank_lower': rank_lower, 'observed_rank': observed}
