"""Fixed synthetic patterns authored independently of the prepared planner."""
import hashlib
import json
from functools import lru_cache

M, K, N = 48, 32, 64
CASES = ("skew-scattered", "skew-contiguous", "near-full", "full", "zero-cancel", "wide-block-slice")
FRAMES = (0, 1, 2, 3, 7, 13, 31, 63)


@lru_cache(maxsize=4)
def _pattern(name):
    a = tuple(sorted((i, (13*i+7*t) % K) for i in range(M) for t in range(8+i % 6)))
    b = tuple(sorted({(k, (5*k+3*t) % 16) for k in range(K) for t in range(8+k % 9)}
                     | {(k, 16+(7*k+11*t) % 44) for k in range(K) for t in range(4+k % 8)}))
    if name == "skew-scattered":
        q = sorted({(i, (17*i+19*t) % N) for i in range(M) for t in range(4)}
                   | {(i, 63) for i in range(0, M, 8)})
    elif name == "skew-contiguous":
        q = [(i, j) for i in range(M) for j in range(4*(i % 6), 4*(i % 6)+5)]
    elif name == "near-full":
        q = [(i, j) for i in range(M) for j in range(N) if (13*i+j) % 10 != 0]
    else:
        q = [(i, j) for i in range(M) for j in range(N)]
    return a, b, tuple(q)


def fixture(name, frame):
    if name not in CASES or frame not in FRAMES:
        raise ValueError("unknown case/frame")
    if name == "zero-cancel":
        s = frame+1
        return ((3, 4), (4, 5), {(0, 0): s, (0, 1): -s, (1, 1): 1, (1, 2): 2},
                {(0, 0): 3, (1, 0): 3, (1, 1): -1, (2, 1): 1},
                ((0, 0), (0, 1), (0, 4), (1, 1), (2, 0)))
    if name == "wide-block-slice":
        # Fixed 12-way block-direct sum; query two blocks and one known
        # off-block zero, leaving the other ten blocks unmaterialized.
        _, _, a0, b0, q0 = fixture("skew-scattered", frame)
        a = {(i+M*t, k+K*t): v*(-1 if t % 2 else 1)
             for t in range(12) for (i,k),v in a0.items()}
        b = {(k+K*t, j+N*t): v*(1+t % 3)
             for t in range(12) for (k,j),v in b0.items()}
        q = tuple(sorted({(i+M*t, j+N*t) for t in (0, 7) for i,j in q0} | {(M, 2*N)}))
        return (12*M, 12*K), (12*K, 12*N), a, b, q
    a, b, requested = _pattern(name)

    def coef(side, i, j):
        n = int.from_bytes(hashlib.sha256(
            f"axiom-projected-v1:{name}:{side}:{i}:{j}:{frame}".encode()).digest()[:4], "big")
        return (-1 if n & 1 else 1)*(1+(n >> 1) % 97)

    return (M, K), (K, N), {(i, k): coef("a", i, k) for i, k in a}, {
        (k, j): coef("b", k, j) for k, j in b}, requested


def oracle(ash, bsh, a, b, requested):
    z = {}
    for i, j in requested:
        v = sum(a.get((i, k), 0)*b.get((k, j), 0) for k in range(ash[1]))
        if v:
            z[i, j] = v
    return z


def audit_pushdown(ash, bsh, a, b, requested):
    # Independent row-expansion audit. The timed baseline uses a different
    # cached per-row/per-column exact output dot, not this oracle helper.
    ar = [{} for _ in range(ash[0])]
    br = [{} for _ in range(bsh[0])]
    qs = [set() for _ in ar]
    for (i, k), v in a.items():
        ar[i][k] = v
    for (k, j), v in b.items():
        br[k][j] = v
    for i, j in requested:
        qs[i].add(j)
    z = {}
    accepted = total = 0
    for i, row in enumerate(ar):
        demand = qs[i]
        out = {}
        for k, x in row.items():
            other = br[k]
            total += len(other)
            small, large = (demand, other) if len(demand) < len(other) else (other, demand)
            for j in small:
                if j in large:
                    accepted += 1
                    out[j] = out.get(j, 0) + x*other[j]
        z.update(((i, j), v) for j, v in out.items() if v)
    return z, accepted, total


def manifest():
    for name in CASES:
        sh, bsh, a, b, q = fixture(name, FRAMES[0])
        for frame in FRAMES:
            args = fixture(name, frame)
            _, _, x, y, r = args
            assert x.keys() == a.keys() and y.keys() == b.keys() and r == q
            actual, accepted, total = audit_pushdown(*args)
            assert actual == oracle(*args)
            if name == "zero-cancel":
                assert actual == {(0, 1): frame+1, (1, 1): 1}
            canonical = json.dumps((sh, bsh, sorted(x.items()), sorted(y.items()), q),
                                   separators=(",", ":")).encode()
            yield dict(case=name, frame=frame, demand=len(q), accepted=accepted,
                       total=total, sha256=hashlib.sha256(canonical).hexdigest())


def fixtures():
    for name in CASES:
        ash, bsh, a, b, requested = fixture(name, FRAMES[0])
        ac, bc = tuple(sorted(a)), tuple(sorted(b))

        def aligned(frame):
            _, _, x, y, _ = fixture(name, frame)
            return tuple(x[c] for c in ac), tuple(y[c] for c in bc)

        yield name, ash, bsh, ac, bc, requested, tuple(map(aligned, FRAMES))


if __name__ == "__main__":
    for case in manifest():
        print(json.dumps(case, sort_keys=True, separators=(",", ":")))
