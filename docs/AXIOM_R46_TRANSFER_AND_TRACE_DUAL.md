# R46 continuation — transfer-tree convolution and trace-dual phase

**Status: opt-in arithmetic experiments. They do not replace the complete R39+ research benchmark or solve the arbitrary-mask R46 decoder.** The new exact disjoint-bank convolution is useful for independent synthesis work. The strongest new phase route removes evaluator normalization and the full root scan for a *verified structured mask subclass*, but rejects arbitrary dense runtime masks. The complete transfer tree was emitted and restored, and its width is impractical. Results are reported on the actual R46 GF4096/GF(2^24) arithmetic representations, not an abstract field-cost estimate alone.

## 1. Research beyond the 2026 abstract corpus

Reviewed a targeted all-years search, not an exhaustive read of every historic arXiv paper:

- [Generic reductions for in-place polynomial multiplication](https://arxiv.org/abs/1902.02967) (2019): full, short and middle product space reductions motivate restricted output contractions; classical memory reuse is not automatically coherent/reversible cleanup.
- [Fast In-place Algorithms for Polynomial Operations](https://arxiv.org/abs/2002.10304) (2020): constant extra-space classical division, interpolation and evaluation motivate low-space approaches but do not by themselves establish native CCX counts.
- [Space-efficient quantum multiplication of polynomials for binary finite fields](https://arxiv.org/abs/1910.02849) (2019) and [Quantum Circuits for Toom-Cook Multiplication](https://arxiv.org/abs/1805.02342) (2018): direct reversible multiplication and pebbling alternatives. The former concerns binary field multiplication; it is not the whole GF4096-coefficient polynomial synthesis architecture.
- [Frobenius Additive FFT](https://arxiv.org/abs/1802.03932) (2018) and [Faster Multiplication for Long Binary Polynomials](https://arxiv.org/abs/1708.09746) (2017): fast finite-field evaluation structures, valuable for reducing Clifford transform overhead; their CPU/asymptotic results do not directly measure the native circuit.
- [A Simple and Fast Algorithm for Computing the N-th Term of a Linearly Recurrent Sequence](https://arxiv.org/abs/2008.08822) (2020) and [Refined complexity bounds for rational reconstruction and XGCD](https://arxiv.org/abs/2609.21051) (2026): fast recurrence/half-GCD algorithms suggest eventual normalization/remainder alternatives. The former returns a selected term, not an arbitrary dense weighted sum of 4095 masked terms.

The implemented bounded convolution uses ordinary exact evaluation/interpolation composed with the existing field tensors, not a claimed reproduction of an additive FFT paper. The phase route derives its own residue identity and reuses the established R44 dual-power rectangle schedule in an unconditional scratchless specialization.

## 2. Native interpolation tensor with exact measured cleanup

For polynomial lengths `a,b` let `s=a+b-1`, choose `s` distinct field points, and interpolate the product from its pointwise evaluations. For rank-`r` scalar multiplication tensor, the composed bilinear map has a constructive upper count `s*r` native CCX. In the actual GF4096 basis `r=42`; the *full* extension GF(2^24) product uses `r=99` (R46's rank-84 is a projected trace-mask product, not generic extension multiplication). Each point and scalar tensor output is lifted into its complete coefficient-output parity mask. Thus each nonlinear term is a single CCX with reversible input/output parity frames and no additional clean scratch. Checking the inverse Vandermonde on every field monomial proves the interpolation identity. All polynomial banks remain disjoint. The oracle supports arbitrary target XOR; measured cleanup is valid only when the target began clean. HMR target and repay all tensor terms' masked diagonal phases before disposing of any source. No additional CCX needed for this clean-target cleanup; coherent cleanup would repeat the oracle.

Measured results (`benchmarks/r46/convolution.json`, 24 arbitrary dirty-target and 24 clean-target measured roundtrips per case, no mismatches):

| Field dimension | Lengths | Direct scalar-tensor CCX | Interpolation CCX | Local width | Interpolation compute CX |
|---:|---|---:|---:|---:|---:|
| 12 | 2×35 | 2,940 | 1,512 | 876 | 1,241,208 |
| 12 | 18×18 | 13,608 | 1,470 | 852 | 1,176,862 |
| 12 | 35×35 | 51,450 | 2,898 | 1,668 | 4,634,706 |
| 24 | 2×6 | 1,188 | 693 | 360 | 208,966 |
| 24 | 6×6 | 3,564 | 1,089 | 552 | 520,250 |
| 24 | 12×12 | 14,256 | 2,277 | 1,128 | 2,331,162 |

Width includes the source and output banks for each standalone operation, but not unrelated live decoder registers. The finite target rank construction can sharply cut CCX while increasing CX. No local width number establishes a combined 889-wire decoder. Direct scalar baselines use the same actual field tensors and target semantics. Additional clean measured cleanup CX, HMR and PCZ costs are in the receipt. Example: 35×35 costs 7,029,710 total CX with cleanup, 828 HMR and 2,898 PCZ, not just 2,898 CCX.

## 3. Complete 35-head transfer tree — negative admission

Represent each R45 synthesis update by a 2×2 polynomial transfer matrix `[[0,1],[q_i,P_i]]`; P_i linear, q_i the known irreducible quadratic. Starting with vector `(1,P_last)`, compare a sequential composition with balanced left-matrix/right-vector product and Strassen internal matrix products (characteristic-two signs). Constant products are free of nonlinear gates; nonconstant products use the interpolation tensor above. Each variable DAG node has its own clean coefficient bank, including addition and constant-convolution outputs. Input heads stay live; HMR uncomputes nodes in reverse topological order while all parents are retained. The complete measured compute→arbitrary output phase→cleanup gate loop was replayed on eight independent random full-size head arrays for each row (24 full replays); all exact direct polynomial references, output phases, input restoration and clean bank restoration agreed.

| Strategy | Actual CCX including measured cleanup | Actual CX including measured cleanup | Width |
|---|---:|---:|---:|
| Sequential interpolation | **27,846** | 23,824,298 | 24,672 |
| Balanced direct matrix product | 37,758 | **18,579,411** | **19,860** |
| Balanced Strassen matrix product | 37,548 | 20,359,791 | 23,376 |

The same sequential recurrence with direct coefficient-pair products would use 52,836 CCX in this measured-cleanup model. No balanced strategy beats sequential nonlinear count at m=35. The enormous width is real, rather than a hidden overwrite/pebble assumption. Even retaining only all 840 head bits plus final independent numerator and locator banks would exceed 889 wires; an in-place transformation or different representation is required. Tree schedules do not promote. See `benchmarks/r46/transfer-tree.json` for full cost census of cutoffs 1,2,4,8,16,35 and actual gate receipts.

## 4. Trace-dual phase without evaluator normalization or root scan

For monic squarefree degree-m `D` split over nonzero field points and proper `N`, Lagrange interpolation gives

`sum_{D(x)=0} N(x) W(x) / D'(x) = [z^(m-1)] (N W mod D)`.

In the R45 chart, error `e_x=N(x)/(D'(x) x U(x))`. Let `dual` be the existing GF4096 trace-dual basis map for bitmask dot products and let `W(x)=dual^-1(mask[x])/(x U(x))`. The requested sign is the absolute trace of the left side. For an admitted interpolation polynomial `W` of degree `L<=m`, reversed monic locator coefficients have reciprocal series `lambda(t)=1/(1+d_{m-1}t+...+d0 t^m)` with only the first L nonconstant words needed. Formal reduction of monomials gives

`[z^(m-1)] (N W mod D) = sum_{i+k>=m-1} n_i w_k lambda_{i+k-(m-1)}`.

Transform the locator prefix **in place** to these reciprocal coefficients, emit trace sign by PCZ/PZ with the runtime trace-dual mask coefficients of W, then undo the reciprocal transformation. Once lambda is available, all contractions are bilinear or linear in existing quantum words with *classical* coefficients; no quantum nonlinear gates needed for phase accumulation. The complete gate stream depends only on m,L, not W values. Runtime masks are classically fitted at L+1 anchors and independently checked against all 4095 locations; prior to gate use nonadmitted masks must be refused/routed to the unchanged general decoder. This does not claim that monic normalization of arbitrary projective outputs is free.

Two concrete reciprocal implementations were replayed. The first uses R41's triangular unit plan. The second uses R44's Frobenius dual-power rectangles but removes conditional-copy banks by composing field rank terms with the overlapping parity source forms. If parity masks agree, their product is linear; otherwise an invertible two-pivot CNOT frame makes both explicit without scratch. Every rectangle updates a disjoint high target interval, preserving all old-source bits. Reversing rectangle order undoes this map. The overlap identity was tested exhaustively for all 15×15 pairs of nonzero four-bit forms, three nonzero target masks and all 64 source/dirty-target input states.

Actual full-size 35-root cases synthesized from syndrome heads: **32 cases × eight degrees × two phase routes**, 512 signed lane replays; zero phase/restoration errors. Both numerator and locator were independently normalized to monic at the word level before invoking these gate routes, so this cost excludes the unsolved quantum synthesis/normalization of projective scale. All input coefficient words are restored, no clean scratch, width 840 (plus any retained extraction carry in integration).

| Admitted mask degree L | Triangular CCX | Frobenius dual-power CCX | Dual-power actual CX |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 880 |
| 2 | 0 | 0 | 2,710 |
| 8 | 2,016 | 1,344 | 75,100 |
| 16 | 9,408 | 5,712 | 657,768 |
| 24 | 22,176 | 12,180 | 2,723,504 |
| 32 | 40,320 | 19,908 | 5,089,964 |
| 35 | 48,552 | **23,604** | 6,406,742 |

For admitted masks this bypasses the normalized evaluator and the 45,045-CCX root phase; at L35 dual-power has 47.6% fewer CCX than that root stage alone. No measured HMR or clean scratch needed by the bypass itself. Gate-count reduction does not prove a full integrated decoder or hardware timing advantage.

**Negative result matters:** all 64 random full-length masks had a nonzero exact coefficient of z^4094 in W. By uniqueness of interpolation on nonzero GF4096 points, no polynomial of degree ≤35 could represent any of them. The coefficient is obtained directly by the multiplicative DFT identity `W_4094=sum_x W(x)*x`; this is an exact refusal witness, not a sample-based heuristic. The admission panel had four accepted positive masks and 67 explicit refusals (three lowered-degree negatives plus the 64 random masks). For arbitrary dense masks, degree L=4094 may be necessary and the prefix bank does not fit the width. There is no general decoder promotion. A large arbitrary W cannot be silently replaced by its low-degree approximation.

## Reproduction

```sh
PYTHONPATH=src python tests/test_r46_transfer_convolution_trace.py
PYTHONPATH=src python scripts/benchmark_r46_convolution.py --output benchmarks/r46/convolution.json
PYTHONPATH=src python scripts/benchmark_r46_transfer_tree.py --cases 8 --output benchmarks/r46/transfer-tree.json
PYTHONPATH=src python scripts/benchmark_r46_trace_dual_phase.py --cases 32 --output benchmarks/r46/trace-dual-phase.json
```

Four independent regression groups pass, covering all small-shape binary basis pairs in both actual fields, overlapping parity forms, gate phase and cleanup, degree/refusal controls, and small transfer trees. Exact signed-lane simulation is the existing research gate IR; official KMB export, whole-decoder integration including generic masks, zero-pivot handling, and complete matched verification remain outstanding.
