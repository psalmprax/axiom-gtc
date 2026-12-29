# R37 unified proof-guided quantum compiler

R36 baseline review head 8653d273ed7ca78b865bb7e7e870530da29f13e6. Three acceptance targets: actual archived decoder resource reduction, previously unseen non-symmetric circuits with external references, and matched held-out STEM learning. No older benchmark, champion, official submission or governance change.

## 1. Actual complete decoder, not a surrogate

AXIOM-LOOP [R37 review](https://github.com/psalmprax/axiom-loop/pull/7) recovered the exact SHA-pinned archived R4 900-qubit candidate and rewrote the complete 1.045 GB input in eight certified commuting-involution passes. All passes independently replayed and reproduced the final file byte-for-byte, with exact signed local operator, guard, retained and classical-column checks.

| Resource | Previous | R37 |
|---|---:|---:|
| Actual instructions | 170,108,587 | 169,814,265 |
| Removed CNOTs | — | 294,028 |
| Allocated qubits | 900 | 900 |
| Peak scratch | 60 | 60 |
| Static three-ary gates | 317,271 | 317,271 |
| Reaction depth | 19,628 | 19,628 |

294,322 actual instruction savings (0.173%). The verified fixed-schedule minimum remains 1,418 existing lifetime changes to reach 889 qubits. The width target is **not achieved**. No official simulator or new leaderboard result. The source-pinned rewrite and compact proof files regenerate candidate SHA256 70be9a990ea9fb886132df460b72ab9a4803a5fd35a7ef3b50b6066fef5673ae. See [decoder evidence](https://github.com/psalmprax/axiom-loop/pull/7); raw file too large for ordinary GitHub.

## 2. Unified circuit execution and independent non-symmetric external tests

The entry point `r37_unified_compiler.compile_task` uses explicit task semantics. For observable circuits it checks exact Clifford transport and chooses between full affine support, affine shared correlations, symplectic cone reduction, factored affine histories with bounded coherent cuts, shared forward/backward cut contraction, and conventional certified Heisenberg fallback. It also exposes finite Fourier charts, explicit spectral search, Hamiltonian evolution, qubitization-QPE, coherent LCU-QSP filtering, amplitude amplification, structured walk and BCH DQI on their own admitted domains. It never substitutes algorithms solely because resource counts seem smaller; unsupported tasks fail closed.

The bidirectional route prepares a shared affine prefix and propagates Pauli interval coefficients through the suffix. Exact support and symmetry quotients eliminate impossible contributions. Independent selected-cut replay checks the prefix, mapped readout and suffix coefficients. Shared Walsh correlation for repeated X translations evaluates many Z-character readouts with one transform and conservative binary64 norm/roundoff bounds. A native optional direct correlation kernel batches masks without fast math or fused contraction; the source, tested Linux x86_64 binary and hashes are retained.

### Fresh root panel

- Two disclosed pilot cases showed raw cut-planning overhead; preserved. Lazy structural selection on 48 circuits admitted 46; current Heisenberg 21, monolithic/streamed affine each 40. Three wide cases admitted only the new common-cut route (64,96,128 ambient wires with 9–10-rank prefixes); two remained refused. Of 43 matched cases the portable lazy route won only 3; median speed ratio 0.332×. This is coverage improvement, not portable universal speed.
- Dedicated shared-Walsh kernel (four cases, 64–256 readouts): 4.48–10.44× over repeated direct affine correlations, all independently dense-checked.
- Native direct batching, 12 new small circuits not used for route design: 12/12 faster than strongest measured old direct-affine/Heisenberg baseline, median 1.63× (range 1.28–1.77×). Both compiled routes and all dense reference values checked. This is CPU implementation performance on the stated panel.
- Separately frozen independent external panel: 10/12 admitted (all 8 hidden noncommuting factor/bridge cases, 2/4 irregular controls). 12/12 explicit native decomposition/frame checks; 5/6 wins versus matched admitted Aer dense (median 4.85×); privileged MPS stronger in two. 64-site hidden-coordinate case used 404 declared complex slots, not arbitrary 64-qubit states; verified with independent privileged per-factor Aer references.
- Independent connected, non-planted local-query panel: 96/96 actual Pauli queries, 6/8 wins vs Aer MPS, median 1.67×; existing per-cone affine/Heisenberg each faster in 6/8. All refusals and losses retained.
- The combined unified router replay on external fixtures also admitted 10/12, agrees with external or externally verified factor references (maximum difference 4.70e-11). No need to claim the router is invariably faster than each specialized method.

Root receipts: [protocol](../benchmarks/r37_bidirectional_protocol.md), [pilot](../benchmarks/r37_bidirectional/pilot.json), [compressed lazy panel](../benchmarks/r37_bidirectional/lazy_panel.json.gz) (exact raw SHA256 alongside), [native holdout](../benchmarks/r37_native_batch_receipt.json), [unified external bridge](../benchmarks/r37_unified_external_bridge.json), [cross-check](../benchmarks/r37_unified_external_crosscheck.json). Independent full report [external](AXIOM_R37_EXTERNAL_FACTORED_AFFINE.md).

## 3. Actual coherent algorithm composition: QSVT/QSP directly on Hamiltonian LCU

Qubitization of a Hermitian signal on each invariant eigenplane has walk matrix W=[[x,s],[-s,x]]; conjugation by diag(1,-i) gives the conventional complex QSP signal [[x,i s],[i s,x]], fixing the signal state. Sector-gated phase rotations and SELECT/reflection calls implement the frozen R36 phases without constructing a dense spectral square root. Opposite phase sequences coherently average scalar real responses, including complex Hermitian terms. Coalesce only exactly representable coefficients; normalization is explicit and comparison always uses the same normalized Hamiltonian.

All 16 frozen fresh cases (8 small ambient dense checks, 8 wide up to 128 wires with exact rank 4–6) reproduced degree-19 polynomial action against independent Chebyshev and eigensolver controls; max error 6.09e-16, coherent branch norm preserved. One cancellation case alpha 278→22; cases with fewer LCU labels retained, no universal reduction. Classical direct Chebyshev was substantially faster on CPU. No physical native SELECT/preparation gate advantage claim. [Protocol](../benchmarks/r37_qubitized_qsp_protocol.md), [receipt](../benchmarks/r37_qubitized_qsp_receipt.json).

## 4. Hybrid quantum STEM model

Two exact archived model checkpoints plus matched common warm initialization. R36 showed shared angle offsets prevented a residual-only gauge from preserving model logits; R37 separates the residual chart, checks initial equality, analytic gradient and independent trained weight replay. A learned primitive-probability composition engine uses model-generated stochastic transition kernels and explicit grammar, not symbolic answer injection into neural inference. Same trained model direct prompts score roughly 50–59% on withheld compositions; composing its learned kernels raises accuracy into 88–98% on the narrow benchmark.

Equal parameter (17,355), common warm start results:

| Arm | Unseen depth 2, seed0 | Seed1 | Fresh depth 3, seed0 | Seed1 |
|---|---:|---:|---:|---:|
| Quantum split | 96.68% | 90.20% | 95.87% | 87.67% |
| Classical trig split | 93.06% | 89.89% | 90.18% | 87.36% |
| Product-state split | 98.11% | 88.08% | 97.07% | 85.86% |
| Exact primitive-table symbolic baseline | 100% | 100% | 100% | 100% |

Quantum beats matched trig on both seeds under this narrowly defined task, but product-state wins seed0 and seed1 quantum vs trig differences are only 4/1,326 and 16/5,184. No consistent quantum-specific superiority or general STEM LLM claim. No new promotion. All 32 actual trained checkpoints saved/reopened, all recorded NLL and accuracy replay exactly. Full [STEM report](AXIOM_R37_STEM_COMPOSITION.md).

## 5. Acceptance

- Actual instruction resource improvement: achieved; 889 width goal remains open.
- Non-symmetric structured simulation: verified bounded positive improvements and increased coverage; universal external superiority not established.
- Unseen STEM transfer: learned composition route demonstrates real architectural improvement; quantum-specific superiority criterion fails.
- Combined focused GTC tests: 30 passed and 4 subtests passed. Decoder independently passed five test groups and complete exact replay. Full-hosted CI, official narrower decoder and physical quantum performance not asserted.

The best next work is collective register/algorithm redesign rather than fixed-schedule allocation, further non-symmetric query decomposition, and larger diverse blind STEM reasoning tasks. Keep admitted classical routes when faster.
