"""Reach every prepared CSR chain batch kernel the native dispatcher selects.

The dispatcher picks, per call, between the scalar loop, fixed-width AVX-512
kernels (4, 8, 16, 24, 32, 48, 64, 96, 128 vectors), a masked-tail kernel for
other widths, a whole-chain int32 kernel and an int32 prefix that widens to
int64 mid-chain. Which one runs depends on the vector count, the stored
coefficient count and the actual magnitudes, so each fixture below is shaped
to land on a specific kernel. verify-local.sh runs this file against the
release build, the scalar reference build (GTC_DISABLE_BATCH_SIMD) and the
ASan/UBSan build; every result is checked against the independent oracle.

The oracle also encodes the documented rejection contract rather than
comparing two libraries: each stage certifies the block-wide input magnitude
against INT64_MAX // max_row_width // max_coefficient before multiplying, a
zero stage or zero block yields zeros, and inputs outside int64 reject. Every
kernel, including the int32 ones, must accept and reject exactly those inputs.
"""
import os
import random
import unittest
from array import array
from axiom_gtc import NativeEngine, SparseTensor, CSRMatrixI64

INT64_MAX = 2**63 - 1
INT32_MAX = 2**31 - 1


def stage_bounds(entries, rows):
    """Largest stored row width and coefficient magnitude of one stage."""
    width = [0]*rows
    for (row, _), _ in entries:
        width[row] += 1
    return max(width, default=0), max((abs(v) for _, v in entries), default=0)


def oracle(dims, stages, vectors):
    """Exact right-associated product per vector, or None if it must reject."""
    lanes = len(vectors)
    current = [list(v) for v in vectors]
    if max((abs(x) for v in current for x in v), default=0) > INT64_MAX:
        return None
    for i in reversed(range(len(stages))):
        width, coefficient = stage_bounds(stages[i], dims[i])
        magnitude = max((abs(x) for v in current for x in v), default=0)
        if not coefficient or not magnitude:
            return [[0]*dims[0] for _ in range(lanes)]
        if magnitude > INT64_MAX//width//coefficient:
            return None
        following = []
        for v in current:
            y = [0]*dims[i]
            for (row, col), value in stages[i]:
                y[row] += value*v[col]
            following.append(y)
        current = following
    return current


def block(vectors, rows):
    """Row-major batch layout: element (row r, vector j) at r*lanes + j."""
    return array('q', (vectors[j][r] for r in rows for j in range(len(vectors))))


@unittest.skipUnless(os.environ.get('GTC_NATIVE_LIBRARY'), 'native library path not configured')
class CSRChainBatchPathTests(unittest.TestCase):
    def setUp(self):
        self.e = NativeEngine(os.environ['GTC_NATIVE_LIBRARY'])

    def matrices(self, dims, stages):
        return [CSRMatrixI64.from_sparse(SparseTensor((m, n), entries))
                for m, n, entries in zip(dims, dims[1:], stages)]

    def check(self, dims, stages, vectors, *, projected_too=True):
        """Execute dense and projected plans and compare both with the oracle.

        Returns the number of vectors whose exact result was compared.
        """
        mats = self.matrices(dims, stages)
        expected = oracle(dims, stages, vectors)
        lanes = len(vectors)
        compared = 0
        modes = (False, True) if projected_too else (False,)
        for projected in modes:
            prepare = self.e.prepare_projected_csr_chain_i64 if projected else self.e.prepare_csr_chain_i64
            with prepare(mats) as plan:
                ins = list(plan.input_coordinates) if projected else list(range(dims[-1]))
                outs = list(plan.output_coordinates) if projected else list(range(dims[0]))
                if projected:
                    # Projected plans omit unreferenced input coordinates and
                    # treat them as zero, so the fixtures keep them zero.
                    referenced = set(ins)
                    self.assertTrue(all(v[j] == 0 for v in vectors for j in range(dims[-1])
                                        if j not in referenced))
                x = block(vectors, ins)
                with self.subTest(dims=dims, lanes=lanes, projected=projected):
                    if expected is None:
                        with self.assertRaises(ValueError):
                            plan.execute_batch(x, lanes)
                    else:
                        self.assertEqual(plan.execute_batch(x, lanes).tolist(),
                                         [expected[j][r] for r in outs for j in range(lanes)])
                        compared += lanes
                    if len(x):
                        # An invalid value in the last lane rejects the whole block.
                        x[-1] = -(2**63)
                        with self.assertRaises(ValueError):
                            plan.execute_batch(x, lanes)
        return compared

    def test_fixed_width_and_masked_tail_lane_counts(self):
        # 2 stages with fewer than 512 stored coefficients stay on the int64
        # kernels: fixed widths 4/8/16/24/32/48/64/96/128, masked tails
        # otherwise, scalar for 1..3. Previously only 1,3,4,8,16,17,128 ran.
        rng = random.Random(510742)
        dims = [8, 17, 5]
        stages = [[((i, j), rng.choice((-3, -1, 1, 2))) for i in range(m) for j in range(n)
                   if rng.random() < 0.45] for m, n in zip(dims, dims[1:])]
        referenced = {j for (_, j), _ in stages[-1]}
        compared = 0
        for lanes in (1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 23, 24, 25, 31, 32, 33, 40, 47, 48, 49,
                      63, 64, 65, 95, 96, 97, 112, 127, 128):
            vectors = [[rng.randint(-50, 50) if j in referenced else 0 for j in range(dims[-1])]
                       for _ in range(lanes)]
            vectors[0] = [0]*dims[-1]
            vectors[-1] = [50 if j in referenced else 0 for j in range(dims[-1])]
            compared += self.check(dims, stages, vectors)
        self.assertGreater(compared, 0)

    def test_int32_whole_chain_kernel(self):
        # Two full 16x16 stages store 512 coefficients, making the int32
        # kernel eligible for 32/48/64/96/128 vectors when the whole-chain
        # bound fits int32. For unit matrices the bound is 256*|x|, so
        # (2**31-1)//256 is the last accepted magnitude and one more must fall
        # back to the int32 prefix and widen, with identical exact results.
        dims = [16, 16, 16]
        ones = [[((i, j), 1) for i in range(16) for j in range(16)]]*2
        rng = random.Random(77113)
        signed = [[((i, j), rng.choice((-3, -2, -1, 1, 2, 3))) for i in range(16) for j in range(16)]
                  for _ in range(2)]
        last_fit = INT32_MAX//256
        for lanes in (32, 48, 64, 96, 128):
            for magnitude in (last_fit, last_fit + 1):
                vectors = [[(-magnitude if lane % 2 else magnitude)]*16 for lane in range(lanes)]
                self.check(dims, ones, vectors)
            for magnitude in (1, 1000, 900_000):
                vectors = [[rng.randint(-magnitude, magnitude) for _ in range(16)] for _ in range(lanes)]
                self.check(dims, signed, vectors)

    def test_int32_compact_final_and_intermediate_stages(self):
        # Compact stages (at most a quarter of rows stored) change where the
        # kernels write: a compact final stage scatters to original rows over
        # a zeroed output; a compact intermediate keeps one slot per stored
        # row plus a shared zero slot. Both need >=512 stored coefficients.
        rng = random.Random(40991)
        def full(m, n, rows=None):
            return [((i, j), rng.choice((-2, -1, 1, 2))) for i in (rows if rows is not None else range(m))
                    for j in range(n)]
        cases = [
            ([64, 16, 32], [full(64, 16, rows=range(0, 64, 8)), full(16, 32)]),   # compact final
            ([16, 64, 16], [full(16, 64), full(64, 16, rows=range(3, 64, 9))]),   # compact intermediate
        ]
        for dims, stages in cases:
            referenced = {j for (_, j), _ in stages[-1]}
            for lanes in (32, 48, 64, 96, 128):
                vectors = [[rng.randint(-40, 40) if j in referenced else 0 for j in range(dims[-1])]
                           for _ in range(lanes)]
                self.check(dims, stages, vectors)

    def test_compact_stages_on_int64_kernels(self):
        # Fewer than 512 stored coefficients keeps compact stages on the int64
        # kernels (fixed widths, masked tails, 4-lane, scalar). The compact
        # intermediate's consumer references both stored and absent rows, so
        # reads of the shared zero slot are exercised too.
        rng = random.Random(30307)
        compact_final = ([64, 16, 8], [
            [((i, j), rng.choice((-2, -1, 1, 3))) for i in range(0, 64, 8) for j in range(16)],
            [((i, j), rng.choice((-1, 1, 2))) for i in range(16) for j in range(8)]])
        compact_middle = ([16, 64, 8], [
            sorted(((i, j), rng.choice((-3, -1, 1, 2))) for i in range(16) for j in rng.sample(range(64), 8)),
            [((i, j), rng.choice((-1, 1, 2))) for i in range(3, 64, 9) for j in range(8)]])
        for dims, stages in (compact_final, compact_middle):
            self.assertLess(sum(map(len, stages)), 512)
            for lanes in (1, 3, 4, 5, 8, 16, 17, 24, 32, 33, 48, 64, 96, 127, 128):
                vectors = [[rng.randint(-30, 30) for _ in range(dims[-1])] for _ in range(lanes)]
                self.check(dims, stages, vectors)

    def test_compact_stages_on_int32_prefix(self):
        # Compact stages inside the int32 prefix: a compact final stage that
        # completes narrow, and a compact first stage whose int32 output
        # (stored rows plus the shared zero slot) is widened mid-chain.
        rng = random.Random(81623)
        final = ([64, 16, 32], [
            [((i, j), 1 << 24) for i in range(0, 64, 8) for j in range(16)],
            [((i, j), 1) for i in range(16) for j in range(32)]])
        middle = ([16, 64, 16], [
            [((i, j), 1 << 20) for i in range(16) for j in range(64)],
            [((i, j), 1) for i in range(3, 64, 9) for j in range(16)]])
        for lanes in (32, 48, 64, 96, 128):
            # Row sums of +-1 patterns stay tiny: narrow to the end.
            narrow = [[1, -1]*16 for _ in range(lanes)]
            for j, v in enumerate(narrow):
                v[j % 32] += 1
            self.check(final[0], final[1], narrow)
            # Width 64 x 1<<20 admits int32 inputs up to 31; first-stage
            # outputs reach 48, so the prefix widens from the compact slots.
            wide = [[rng.choice((-3, 3)) for _ in range(16)] for _ in range(lanes)]
            wide[-1] = [3]*16
            self.check(middle[0], middle[1], wide)

    def test_int32_prefix_widens_then_accepts_or_rejects(self):
        # The first stage narrows but the whole-chain bound does not fit int32,
        # so the prefix runs in int32 and widens once at the large left stage.
        # 1<<25 widens and completes exactly in int64; 1<<50 and 1<<60 widen
        # and then fail the unchanged int64 certificate, rejecting the block.
        dims = [16, 16, 16, 16]
        for lanes in (32, 48, 64, 96, 128):
            for left in (1 << 25, 1 << 50, 1 << 60):
                stages = [[((i, j), left) for i in range(16) for j in range(16)],
                          [((i, j), -1 if j % 2 else 1) for i in range(16) for j in range(16)],
                          [((i, j), 1 if i % 2 else -1) for i in range(16) for j in range(16)]]
                rng = random.Random(lanes*left % 1000003)
                vectors = [[rng.randint(-3, 3) for _ in range(16)] for _ in range(lanes)]
                vectors[-1] = [3]*16
                self.check(dims, stages, vectors)

    def test_int32_prefix_stays_narrow_by_actual_magnitude(self):
        # A 1<<24 left coefficient makes the conservative whole-chain bound
        # miss int32, but the actual first-stage output stays small, so the
        # prefix completes in int32 without widening. A block whose first
        # stage cancels exactly ends as zeros.
        dims = [16, 16, 16]
        stages = [[((i, j), 1 << 24) for i in range(16) for j in range(16)],
                  [((i, j), 1) for i in range(16) for j in range(16)]]
        for lanes in (32, 48, 64, 96, 128):
            small = [[3, -3]*8 for _ in range(lanes)]
            for j, v in enumerate(small):
                v[j % 16] += 2 if j % 3 else -1   # row sums in {-1, 2}
            self.check(dims, stages, small)
            cancelling = [[3, -3]*8 for _ in range(lanes)]
            self.assertEqual(oracle(dims, stages, cancelling), [[0]*16 for _ in range(lanes)])
            self.check(dims, stages, cancelling)

    def test_oracle_rejection_model_matches_documented_bound(self):
        # Guard the oracle itself: one stage, one row of width 2 and
        # coefficient 3 accepts exactly up to INT64_MAX//2//3.
        dims, stages = [1, 2], [[((0, 0), 3), ((0, 1), -3)]]
        limit = INT64_MAX//2//3
        self.assertEqual(oracle(dims, stages, [[limit, limit]]), [[0]])
        self.assertIsNone(oracle(dims, stages, [[limit + 1, 0]]))
        self.assertIsNone(oracle(dims, stages, [[-(2**63), 0]]))
        self.assertEqual(oracle(dims, stages, [[0, 0]]), [[0]])


if __name__ == '__main__':
    unittest.main()
