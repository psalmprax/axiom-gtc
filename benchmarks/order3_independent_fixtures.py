"""Fixed synthetic restriction cases, designed separately from the benchmark.

The two fallback families have rank at most one on the first cut after
trimming singleton slices. The negative family has that obstruction before
any trimming. A linear restriction cannot raise a flattening's rank.
"""
from hashlib import sha256
from itertools import product
import json

SHAPE = (2, 4, 8)
I = ((1, 0), (0, 1))
U = ((1, 1), (1, 2))
V = ((2, 1), (1, 1))
M = ((1, -1), (0, 1))
TARGET = {(0, 0, 0): 1, (1, 1, 1): 1}
IDENTITY_LABELS = tuple(tuple(range(n)) for n in SHAPE)
RELABEL = (IDENTITY_LABELS[0], (2, 0, 3, 1), tuple((3*k+5) % 8 for k in range(8)))


def weight(family, j, k):
    digest = sha256(f"gtc-eval-v1:{family}:{j}:{k}".encode()).digest()
    return 1 + int.from_bytes(digest[:2], "big") % 17


def inverse(matrix):
    (a, b), (c, d) = matrix
    assert a*d-b*c == 1
    return ((d, -b), (-c, a))


def construct(family):
    if family == "A":
        values = {(0, 0, 0): 1, (1, 1, 1): 1}
        values.update({(0, j, k): weight(family, j, k)
                       for j, k in product((2, 3), range(2, 8))})
        return values, (I, I, I)
    if family == "B":
        values = {(0, 0, 0): 1}
        values.update({(i, j, 1): 1 for i, j in product(range(2), repeat=2)})
        values.update({(i, j, k): weight(family, j, k)
                       for i, j, k in product(range(2), (2, 3), range(2, 8))})
        return values, (M, M, I)
    if family == "C":
        values = {(i, j, k): sum(U[i][a]*V[j][a]*U[k][a] for a in range(2))
                  for i, j, k in product(range(2), repeat=3)}
        values.update({(i, j, k): weight(family + str(i), j, k)
                       for i, j, k in product(range(2), (2, 3), range(2, 8))})
        return values, (inverse(U), inverse(V), inverse(U))
    return {(i, j, k): (i+1)*weight(family, j, k)
            for i, j, k in product(range(2), range(4), range(8))}, None


def manifest():
    for prime, family in product((None, 31), "ABCD"):
        values, witness = construct(family)
        for alt, perm in enumerate((IDENTITY_LABELS,) if family == "D" else (IDENTITY_LABELS, RELABEL)):
            def norm(v):
                return v if prime is None else v % prime
            entries = tuple(sorted((tuple(perm[a][j] for a, j in enumerate(ix)), norm(v))
                                   for ix, v in values.items() if norm(v)))
            lookup = dict(entries)
            if witness is None:
                assert all(norm(lookup.get((1, j, k), 0)-2*lookup.get((0, j, k), 0)) == 0
                           for j, k in product(range(4), range(8)))
                maps = None
            else:
                maps = tuple(tuple(sorted(((i, perm[a][j]), norm(block[i][j]))
                                          for i, j in product(range(2), repeat=2) if norm(block[i][j])))
                             for a, block in enumerate(witness))
                rows = tuple(map(dict, maps))
                for t in product(range(2), repeat=3):
                    exact = sum(v*rows[0].get((t[0], x[0]), 0)*rows[1].get((t[1], x[1]), 0)
                                *rows[2].get((t[2], x[2]), 0) for x, v in entries)
                    assert norm(exact) == TARGET.get(t, 0)
            if family in "AB":
                ks = {k for k in range(8) if sum(x[2] == k for x in lookup) > 1}
                assert ks
                assert all(norm(lookup.get((1, j, k), 0)
                                - (family == "B")*lookup.get((0, j, k), 0)) == 0
                           for j, k in product(range(4), ks))
            payload = dict(shape=SHAPE, entries=entries, prime=prime, target=tuple(TARGET.items()))
            h = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            yield dict(payload, name=f"{family}-{prime or 'Q'}-{alt}",
                       expected="no_block_witness" if family == "D" else "found",
                       oracle={"A": "singleton-rank-one-trim-fallback", "B": "mixed-rank-one-trim-fallback",
                               "C": "mixed-known-witness", "D": "global-first-cut-rank-one"}[family],
                       maps=maps, input_sha256=h)


def fixtures():
    for case in manifest():
        yield tuple(case[k] for k in ("name", "shape", "entries", "prime", "expected"))


if __name__ == "__main__":
    cases = list(manifest())
    assert len(cases) == len({case["input_sha256"] for case in cases}) == 14
    for case in cases:
        print(json.dumps(case, sort_keys=True, separators=(",", ":")))
