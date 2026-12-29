# R46 candidate: runtime-mask projected bilinear tensor

This opt-in experiment instantiates the idea of reducing a cubic phase via its disjoint-register bilinear tensor, as discussed by Khoruzhii, Gelß and Pokutta, [Tensor Decomposition for Non-Clifford Gate Minimization](https://arxiv.org/abs/2602.15285v2) (17 Feb 2026; revised 26 Oct 2026). Their flip-graph methods are not claimed to have been reproduced. This is a separate exact factorization of the R45 **projected** multiplication, not a rank-84 full extension multiplier.

In the existing quadratic field K/F (F=GF4096, w²=w+delta), write inputs a+bw, c+dw. Let classical trace-dual mask weights be p and q. The projection of their product is

`p(ac+delta bd)+q(ad+bc+bd) = a(pc+qd)+b(qc+(delta p+q)d)`.

Each term on the right is a 42-product F tensor. Its right parity is a classically selected linear function of the original 24 input bits. Accumulate that parity into the existing clean helper by PCX (the R45 parity-mask primitive), use a native CCX on the left parity/helper/output pivot with reversible linear fanout, and erase the helper by reversing PCX. No new qubit or measured debt. This identity holds for all masks including zero. The existing subsequent projected-phase repayment is unchanged.

## Evidence

The full 24×24×24 trilinear basis identity (13,824 vector coefficients) is independently compared with the R45 rank-99 contraction. 256 random mask and arbitrary target gate tests compare signed phase, value and restoration against R45. Separate scalar field reference tests use the product and trace dual directly. The actual R45 extraction entry point was replayed on identical 64 fresh full-weight 35-root cases and restored with independent reverse HMR streams; all had zero errors.

| Metric | Baseline | Opt-in |
|---|---:|---:|
| Projected block CCX | 99 | 84 |
| Projected block CX | 4,260 | 1,764 |
| Projected block PCX | 1,188 | 4,032 |
| Projected block HMR | 99 | 0 |
| Full extraction CCX |188,397|187,362|
| Full extraction CX |11,143,304|10,971,080|
| Full extraction PCX |81,972|278,208|
| Full extraction HMR |23,391|16,560|
| Full extraction PCZ |45,126|38,295|
| Width |889|889|

Raw receipt `benchmarks/r45/r46_projected_tensor_receipt.json`. Run `PYTHONPATH=src:. python -B scripts/benchmark_r46_projected_tensor.py --cases 64` with Python dependencies installed. The replay is a research gate IR, not an official KMB export or hardware timing result. The increase in classically conditioned CX is an explicit tradeoff; classical reaction depth and KMB-compatible control lowering remain untested. Baseline default preserved. New route invoked with `extract_gates(..., fast=True, projector=projected_product84)` for both forward and reverse. The unchanged R45 root stage adds 45,045 CCX, so the hypothetical core subtotal is 232,407 CCX and remaining allowance 84,864 against R39's 317,271 static reference. Synthesis and derivative normalization remain unimplemented in this experiment; no complete decoder or leaderboard claim.
