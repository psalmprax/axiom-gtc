"""Opt-in bounded prime-dimensional many-hypercube QEC experiment.

The local [[6,4,2]] CSS matrices follow Nishi & Goto, arXiv:2610.11225,
Eq. (9) and the logical operators directly below it. The L2 decoder is
an independently implemented, uncapped small-level variant of the
level-by-level minimum-distance search (Appendix A.2). No hardware model,
full teleportation/extraction circuit, threshold estimate, or L3 claim.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb, log2
from typing import Dict
import numpy as np

HZ1 = np.array([[1, 1, 1, 1, 1, 1]], dtype=np.int64)
HX1 = np.array([[1, -1, 1, -1, 1, -1]], dtype=np.int64)
LZ1 = np.array([[1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0],
                [0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 1, 1]], dtype=np.int64)
LX1 = np.array([[0, 1, -1, 0, 0, 0], [-1, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, -1], [0, 0, 0, -1, 1, 0]], dtype=np.int64)

def check_prime(q: int) -> None:
    if not isinstance(q, (int, np.integer)) or q < 2 or any(q % i == 0 for i in range(2, int(q**0.5)+1)):
        raise ValueError("q must be prime; modular arithmetic is not a field for composite q")


def rank_mod(a: np.ndarray, q: int) -> int:
    """Independent exact finite-field Gaussian elimination."""
    check_prime(q)
    a = np.array(a, dtype=np.int64, copy=True) % q
    r = 0
    for col in range(a.shape[1]):
        pivot = next((i for i in range(r, len(a)) if a[i, col]), None)
        if pivot is None:
            continue
        a[[r, pivot]] = a[[pivot, r]]
        a[r] = (a[r] * pow(int(a[r, col]), -1, q)) % q
        for i in range(len(a)):
            if i != r:
                a[i] = (a[i] - a[i, col] * a[r]) % q
        r += 1
        if r == len(a):
            break
    return r


@dataclass(frozen=True)
class MHC2:
    q: int
    hx: np.ndarray
    hz: np.ndarray
    lx: np.ndarray
    lz: np.ndarray


def mhc2(q: int) -> MHC2:
    """L2 [[36,16,4]]_q, physical coordinates block-major (outer, inner)."""
    check_prime(q)
    I = np.eye(6, dtype=np.int64)
    hx = np.concatenate((np.kron(I, HX1), np.kron(HX1, LX1))) % q
    hz = np.concatenate((np.kron(I, HZ1), np.kron(HZ1, LZ1))) % q
    lx, lz = np.kron(LX1, LX1) % q, np.kron(LZ1, LZ1) % q
    for a in (hx, hz, lx, lz):
        a.setflags(write=False)
    return MHC2(q, hx, hz, lx, lz)


def validate_code(code: MHC2) -> dict:
    q = code.q
    assert not np.any(code.hx @ code.hz.T % q)
    assert not np.any(code.lx @ code.hz.T % q)
    assert not np.any(code.lz @ code.hx.T % q)
    assert np.array_equal(code.lz @ code.lx.T % q, np.eye(16, dtype=np.int64))
    rx, rz = rank_mod(code.hx, q), rank_mod(code.hz, q)
    assert rx == rz == 10
    assert rank_mod(np.vstack((code.hx, code.lx)), q) == 26
    assert rank_mod(np.vstack((code.hz, code.lz)), q) == 26
    # A sign-coordinate transformation maps Z decoding to the same X decoder.
    D = np.kron(HX1[0], HX1[0])
    assert rank_mod(np.vstack((code.hx, code.hz * D)), q) == rx
    assert rank_mod(np.vstack((code.hx, code.lx, code.lz * D)), q) == 26
    return {"n": 36, "k": 16, "hx_rank": rx, "hz_rank": rz,
            "commutes": True, "logical_pairing_identity": True,
            "z_to_x_signed_coordinate_equivalence": True,
            "logical_x_witness_weight": int(np.count_nonzero(code.lx[0])),
            "logical_z_witness_weight": int(np.count_nonzero(code.lz[0]))}


def entropy_q(p: float, q: int) -> float:
    check_prime(q)
    if not 0 <= p <= (q-1)/q:
        raise ValueError("p must lie on monotone entropy branch")
    if p == 0:
        return 0.0
    if p == (q-1)/q:
        return 1.0
    return (-(1-p)*log2(1-p)-p*log2(p/(q-1)))/log2(q)


def inverse_entropy_q(h: float, q: int) -> float:
    if not 0 <= h <= 1:
        raise ValueError("entropy outside [0,1]")
    check_prime(q)
    if h == 0:
        return 0.0
    if h == 1:
        return (q-1)/q
    lo, hi = 0.0, (q-1)/q
    for _ in range(65):
        mid = (lo+hi)/2
        if entropy_q(mid, q) < h:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


@dataclass
class MinBucket:
    weight: int
    # Counts of all physical errors attaining minimum weight, keyed by logical class.
    classes: Dict[bytes, int]


def axis_catalogue(h: np.ndarray, l: np.ndarray, q: int) -> tuple[dict, dict]:
    """Exhaustive zero/single/double data errors; exact min-distance classes.

    Also certifies absence of nontrivial weight <=3 undetected logicals:
    compare equal-syndrome errors of combined weight <=3. Witness weight4
    is provided separately by explicit logical operators in validate_code.
    """
    check_prime(q)
    if q > 13:
        raise ValueError("bounded exhaustive catalogue admits prime q <=13")
    n = h.shape[1]
    h = np.asarray(h, dtype=np.int64)
    l = np.asarray(l, dtype=np.int64)
    table: dict[bytes, MinBucket] = {}
    grouped: list[dict[tuple[bytes, bytes], int]] = [dict(), dict(), dict()]
    for w in range(3):
        if w == 0:
            batches = [(np.zeros((1, len(h)), dtype=np.int64), np.zeros((1, len(l)), dtype=np.int64))]
        else:
            values = np.indices((q-1,)*w, dtype=np.int64).reshape(w,-1).T+1
            batches = ((values @ h[:, inds].T % q, values @ l[:, inds].T % q) for inds in combinations(range(n), w))
        for syndromes, labels in batches:
            for s, z in zip(syndromes.astype(np.uint8), labels.astype(np.uint8)):
                key, logical = s.tobytes(), z.tobytes()
                g = grouped[w]
                g[key, logical] = g.get((key,logical), 0)+1
                bucket = table.get(key)
                if bucket is None:
                    table[key] = MinBucket(w, {logical: 1})
                elif bucket.weight == w:
                    bucket.classes[logical] = bucket.classes.get(logical,0)+1
    # Uniform tie among distinct logical classes; exact rational failure mass
    # by tie cardinality instead of floating-point summation over all errors.
    from fractions import Fraction
    metrics = {"syndromes": len(table), "conditional_by_weight": []}
    for w, g in enumerate(grouped):
        fails = Fraction(0)
        ambiguous = lower_weight_collision = 0
        for (s,z), count in g.items():
            bucket = table[s]
            if bucket.weight < w:
                lower_weight_collision += count
                if z not in bucket.classes:
                    # No difference of weight <=3 can be a nontrivial logical.
                    raise AssertionError("distance certificate failed")
            if w < 2 and len(bucket.classes) != 1:
                raise AssertionError("ambiguous correction within guaranteed radius")
            if len(bucket.classes) > 1:
                ambiguous += count
            fails += count * (1-Fraction(1,len(bucket.classes))) if z in bucket.classes else count
        count = sum(g.values())
        assert count == comb(n,w)*(q-1)**w
        probability = fails/count
        metrics["conditional_by_weight"].append({"weight":w,"patterns":count,
            "ambiguous_patterns":ambiguous,"lower_weight_same_class_collisions":lower_weight_collision,
            "failure_fraction": str(probability), "failure_probability":float(probability)})
    # Absence of min-class discrepancies for zero/one vs <=2 proves distance >=4.
    metrics["distance_lower_bound"] = 4
    return table, metrics


def weight2_analytic_certificate(q: int, table: dict, code: MHC2) -> dict:
    """Independent collision-shape proof checks for every prime-q field.

    Augmented base columns have a unit integer minor and one full-support
    dependence; consequently no two distinct combinations on <=2 columns
    of the same total coefficient can coincide. See accompanying theorem.
    Verify the predicted syndrome multiplicities with one normalized
    first amplitude per coordinate pair and every nonzero ratio; by the
    field's multiplicative symmetry this covers all first amplitudes.
    """
    from itertools import permutations
    from fractions import Fraction
    check_prime(q)
    if code.q != q:
        raise ValueError("code/field mismatch")
    augmented = np.vstack((HZ1,LZ1))
    a = augmented[:,:5]
    det = sum((-1)**sum(p[i]>p[j] for i in range(5) for j in range(i+1,5)) *
              int(np.prod([a[i,p[i]] for i in range(5)])) for p in permutations(range(5)))
    assert det == 1 and not np.any(augmented @ HX1.T)
    counts = {"same_outer_opposite_tie6":0,"same_inner_opposite_tie6":0,
              "distinct_outer_inner_equal_tie2":0,"unambiguous":0}
    for i,j in combinations(range(36),2):
        for b in range(1,q):
            s=((code.hz[:,i]+b*code.hz[:,j])%q).astype(np.uint8).tobytes()
            bucket=table[s]; assert bucket.weight==2
            if i//6==j//6 and b==q-1:
                expected,key=6,"same_outer_opposite_tie6"
            elif i%6==j%6 and b==q-1:
                expected,key=6,"same_inner_opposite_tie6"
            elif i//6!=j//6 and i%6!=j%6 and b==1:
                expected,key=2,"distinct_outer_inner_equal_tie2"
            else:
                expected,key=1,"unambiguous"
            assert len(bucket.classes)==expected
            counts[key]+=1
    assert counts=={"same_outer_opposite_tie6":90,"same_inner_opposite_tie6":90,
                   "distinct_outer_inner_equal_tie2":450,"unambiguous":630*(q-2)}
    f=Fraction(25,42*(q-1))
    return {"unit_minor_integer_determinant":det,"full_support_null_vector":HX1[0].tolist(),
            "normalized_amplitude_cases":630*(q-1),"tie_counts":counts,
            "actual_weight2_error_patterns":630*(q-1)**2,
            "analytic_uniform_tie_failure_fraction":str(f),"analytic_uniform_tie_failure_probability":float(f)}


@lru_cache(maxsize=256)
def _choices(sizes: tuple[int,...]) -> np.ndarray:
    return np.indices(sizes, dtype=np.int64).reshape(len(sizes),-1).T


def llmd_labels(observed: np.ndarray, q: int) -> tuple[int, set[bytes]]:
    """Independent uncapped L2 level-wise min-distance candidate search.

    Every choice of five inner minimum candidate rows is enumerated;
    sixth row is constrained by outer checks. Its exact physical distance
    is determined using the six coordinate differences to the gauge line.
    Uniform tie over distinct logical labels avoids duplicate paths.
    """
    check_prime(q)
    if q > 13:
        raise ValueError("bounded L2 decoder admits prime q <=13")
    x = np.asarray(observed, dtype=np.int64).reshape(6,6) % q
    syndromes = x.sum(axis=1) % q
    local = x @ LZ1.T % q
    candidates = [((local[j]-syndromes[j]*LZ1.T) % q) if syndromes[j] else local[j:j+1] for j in range(6)]
    local_cost = syndromes != 0
    best = 37
    labels = set()
    for anchor in range(6):
        others = [j for j in range(6) if j != anchor]
        arrays = [candidates[j] for j in others]
        indices = _choices(tuple(len(a) for a in arrays))
        selected = np.stack([a[indices[:,k]] for k,a in enumerate(arrays)], axis=1)
        needed = -selected.sum(axis=1) % q
        # Any label has q physical representatives: needed @ LX1 + t * HX1.
        offsets = ((x[anchor] - needed @ LX1) * HX1[0]) % q
        max_matches = (offsets[:,:,None] == offsets[:,None,:]).sum(axis=2).max(axis=1)
        costs = 6 - max_matches + int(local_cost[others].sum())
        min_cost = int(costs.min())
        if min_cost > best:
            continue
        if min_cost < best:
            labels.clear(); best = min_cost
        keep = costs == min_cost
        inner = np.empty((int(keep.sum()),6,4), dtype=np.int64)
        inner[:,others,:] = selected[keep]
        inner[:,anchor,:] = needed[keep]
        logical = (np.einsum('ij,bjk->bik', LZ1, inner) % q).reshape(-1,16).astype(np.uint8)
        labels.update(v.tobytes() for v in logical)
    return best, labels


class MHC2Decoder:
    """Exact bounded catalogue with full L2 LLMD fallback.

    The catalogue is a syndrome-only optimization of the LLMD search at
    global distance <=2: any such optimum requires nonlocal correction of
    at most one inner block. Beyond this bound fallback remains a heuristic.
    """
    def __init__(self, q: int):
        self.code = mhc2(q)
        self.lookup, self.audit_x = axis_catalogue(self.code.hz, self.code.lz, q)
        self.audit_z = axis_catalogue(self.code.hx, self.code.lx, q)[1]
        self.fallback_calls = 0
        self.total_calls = 0
        self.sign = np.kron(HX1[0], HX1[0])
        self.zero = bytes(16)

    def success_probability(self, observed: np.ndarray, *, z_axis: bool=False) -> float:
        q = self.code.q
        raw = np.asarray(observed, dtype=np.int64).reshape(36)
        if z_axis:
            raw = raw * self.sign % q
        synd = (self.code.hz @ raw % q).astype(np.uint8).tobytes()
        self.total_calls += 1
        if (bucket := self.lookup.get(synd)) is not None:
            label = (self.code.lz @ raw % q).astype(np.uint8).tobytes()
            return 1/len(bucket.classes) if label in bucket.classes else 0.0
        self.fallback_calls += 1
        _, labels = llmd_labels(raw, q)
        return 1/len(labels) if self.zero in labels else 0.0

    def direct_success_probability(self, observed: np.ndarray) -> float:
        _, labels = llmd_labels(observed, self.code.q)
        return 1/len(labels) if self.zero in labels else 0.0


def sum_exponents(xc: int, zc: int, xt: int, zt: int, q: int) -> tuple[int,int,int,int]:
    """Conjugation by modular SUM for generalized Paulis, phase ignored."""
    return xc % q, (zc-zt) % q, (xt+xc) % q, zt % q


def verify_sum(code: MHC2, decoder: MHC2Decoder) -> dict:
    """Transversal logical SUM and all single-location Pauli support.

    Single-location post-SUM Pauli alternatives factor into independently
    verified per-block one-site X/Z components. We count the Cartesian
    product exactly without enumerating each quadruple on 36 locations.
    """
    q = code.q
    # Independent state-basis phase check for generators; linearity then gives arbitrary exponents.
    checks = 0
    for exp in ((1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)):
        xc,zc,xt,zt = exp
        a,b,c,d = sum_exponents(*exp,q)
        for u in range(q):
            for v in range(q):
                # SUM P SUM^-1 on |u,v>, independent modular basis path.
                u0,v0 = u,(v-u)%q
                output = ((u0+xc)%q,(v0+xt+u0+xc)%q)
                phase = (zc*u0+zt*v0)%q
                assert output == ((u+a)%q,(v+c)%q) and phase == (b*u+d*v)%q
                checks += 1
    # Logical X and Z generator images under transversal physical SUM:
    # Xc -> Xc Xt and Zt -> Zc^-1 Zt; same coefficients on each block.
    # Stabilizer rows map product-to-product by exactly the same rule.
    physical_checks = 0
    for row in np.vstack((code.lx,code.hx)):
        zeros = np.zeros(36,dtype=np.int64)
        result = np.array([sum_exponents(a,0,0,0,q) for a in row])
        assert np.array_equal(result[:,0],row) and np.array_equal(result[:,2],row)
        assert np.array_equal(result[:,1],zeros) and np.array_equal(result[:,3],zeros)
        target = np.array([sum_exponents(0,0,a,0,q) for a in row])
        assert np.array_equal(target[:,2],row)
        assert not np.any(target[:,[0,1,3]])
        physical_checks += 2
    for row in np.vstack((code.lz,code.hz)):
        result = np.array([sum_exponents(0,0,0,a,q) for a in row])
        assert np.array_equal(result[:,1],(-row)%q) and np.array_equal(result[:,3],row)
        control = np.array([sum_exponents(0,a,0,0,q) for a in row])
        assert np.array_equal(control[:,1],row)
        assert not np.any(control[:,[0,2,3]])
        physical_checks += 2
    one_site_checks = 0
    for i in range(36):
        for a in range(1,q):
            error = np.zeros(36,dtype=np.int64); error[i] = a
            assert decoder.success_probability(error) == 1
            assert decoder.success_probability(error,z_axis=True) == 1
            one_site_checks += 2
    return {"basis_generator_action_checks":checks,"logical_and_stabilizer_generator_images":physical_checks,
        "one_site_axis_checks":one_site_checks,"post_SUM_single_location_pauli_fault_alternatives":36*(q**4-1),
        "uncorrectable_alternatives_under_ideal_separate_axis_recovery":0,
        "scope":"transversal gate faults only; excludes preparation, measurement, extraction, recovery, idles and coherent hardware errors"}
