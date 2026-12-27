# R14: exact output-parametric affine path compiler, modulo-eight interference, and batched cyclotomic contraction

**Status:** implementation and local verification, no GitHub write. This is a new bounded exact basis-amplitude/probability route for connected Clifford+T/CCZ/CCX circuits with computational-basis input. It extends beyond R13 commuting Hamiltonians and differs from the existing exact temporal tensor simulator, which was inspected and preserved. It is not a universal polynomial-time simulator, physical quantum speedup, or QEC reliability result.

## Why the preceding approach can fail

The existing GTC `SeparatorTensorSimulator` represents intermediate wire segments and gate truth tables as tensors; `ParityQuotientTensorSimulator` can eliminate particular weighted two-bit relations. Global reversible Clifford tails can nevertheless introduce a wide temporal graph even when their only effect on a basis query is a reversible change of output coordinates. R14 does not allocate deterministic wire-history tensors. It derives terminal constraints, solves them symbolically once, then contracts only genuinely free quantum paths. The old exact routes remain available.

## Exact output-coordinate chart

For each wire keep a binary affine form `(mask,constant)` in the Hadamard path variables `h`. Every H introduces one new variable `v` and a phase `4*old*v` modulo 8, along with a factor `1/sqrt(2)`. T, S, Z and their inverses contribute integer phase weights on affine wire forms; CX and SWAP update the affine forms exactly. Y is X times its exact phase. CZ/CCZ contribute a product of two/three Boolean forms times 4. The identity `CCX = H_target CCZ H_target` handles the nonlinear classical gate without nonlinear wire assignments, adding exactly two H variables and their normalization. All admitted gates are existing GTC gate names.

The ordered gate sequence therefore defines each physical output bit by a linear equation `A h = y xor b` and an integer phase polynomial `phi(h) mod 8`. Compute rank `r` and express all pivot Hadamard variables as affine functions of free paths `f` and requested output `y`. **The output bits remain symbolic**: the same pivot chart, phase-factor scopes and elimination plan are reused for every target. Nonadmissible targets are exactly zero. For any admissible target,

```
<y|U|initial> = 2^(-H/2) * sum_{f in GF(2)^(H-r)} omega^phi(f,y),
omega = exp(i*pi/4).
```

A large dense final CNOT network changes the terminal map and thus output masks, but after symbolic substitution it need not add a single free path or increase the separator width. An independent terminal checker verifies rank via ascending binary pivots, verifies every constraint as a true original row dependence, verifies all output equations modulo the constraint space, and verifies that each free coordinate is preserved identically.

## Modulo-eight polynomial relation discovery

A parity of any set of Boolean literals satisfies

```
XOR(l1,...,lm) = sum_{nonempty S} (-2)^(|S|-1) prod_{i in S} li.
```

Modulo 8, only degrees 1, 2 and 3 survive. If a phase coefficient is divisible by 2 or 4, only degrees up to 2 or 1 survive respectively. Keep output-only parities symbolic; they are not separator vertices. Expand only when bounded, merge identical idempotent products modulo 8, and discard complementary products. In particular large phase scopes can disappear via destructive algebraic cancellation **before** any graph contraction. Select deterministically between factored parity and multilinear representations using table-cell work and width caps, not sampled amplitudes. An independently implemented checker in `mod8_phase_certificate.py` uses repeated `a xor b = a+b-2ab` in a Boolean-idempotent polynomial ring rather than subset expansion. It treats distinct output parity literals as independent formal bits, which is a stronger identity than testing a subset of outputs, and expresses complements as `1-literal`. The expanded route is admitted only after exact equality; if verification exceeds its work cap the factored route or temporal fallback is retained. Tampered coefficient and budget controls reject.

## Exact batched contraction

Reuse one separator plan from the existing exact local planner, but on a different network containing only free H variables. Compile each local phase table into integer residues modulo 8; batch all query output parameters over the same scopes. Coefficients are exact integers in the ring `Z[omega]/(omega^4+1)`. Ring multiplication is vectorized with int64 as long as a certified L1 bound on represented path counts permits it; larger intermediates promote to arbitrary-precision Python integer arrays before operations. Each factor corresponds to disjoint eliminated paths, so the L1 product/sum bound is valid; no silent overflow or floating truncation occurs. Final normalization uses the existing exact `Cyclo`: even H count gives denominator `2^(H/2)`; odd H multiplies by `omega-omega^3` and denominator `2^((H+1)/2)`. Resource caps bound per-batch structural table cells, contraction/phase work, input gates, H count and query count (not measured process RSS or full circuit state storage).

The public new route exposes exact `basis_amplitude`, `basis_amplitudes`, `basis_probability`, `basis_probabilities`; unlike temporal doubled-state routines it does **not** implement arbitrary Pauli expectations, marginals, sampling or arbitrary initial superpositions. Existing temporal engines remain for those tasks. The portfolio chooses affine for large/repeated basis queries and falls back when affine resource caps refuse; very small one-shot queries stay on old exact route. Both may refuse high-width cases, and routing is a deterministic heuristic, not a proof of fastest method across all circuits.

## Independent evidence

All numeric comparisons use the existing exact cyclotomic representation for simulator-versus-simulator equality, and an independent physical nearest-neighbor numerical MPS for larger reference values. The large circuit is a noncommuting echo `V† M V` where `V=H_all D H_all`, D includes every adjacent pair parity T/TDG interaction and single-qubit phases, M includes additional T and H/T/H rotations. A long random distant CX tail hides the physical output chart. The independent MPS simulates every local gate of the core and uses the reversible bit-map of the tail only to permute queried labels. It does not use affine path equations, phase-polynomial simplification or separator elimination. All chain cuts are genuinely entangled (Schmidt ranks up to 4, nonzero entropy); the construction is structured (bounded entanglement in the core), not random universal circuits or separate product factors. MPS reference uses QR/SVD and discards only singular values ≤1e-14 (reported squared discard, zero measured in these cases). Floating numerical metrics do not establish mathematical exactness; exactness follows from integer contraction and exact small-panel agreement.

`selected-timing.json`: final end-to-end route selection and independent polynomial verification included, 128 matched exact outputs, interleaved three repetitions against R13 temporal separator and parity quotient with the same caps. R14 median 0.040744 s, temporal separator 8.40609 s (206.31×), parity quotient 9.94328 s (244.04×); even the slowest new run versus fastest old runs gives 61.35× and 47.31× respectively. All 128 symbolic cyclotomic outputs exactly equal. Timing variability on the shared CPU host is recorded. Do not compare the direct-engine timings to unrelated hardware. `receipt.json`, `large-receipt.json`, `large-highamp-receipt.json` record exploratory benchmark before the final independent normal-form check was added; `final-large-receipt.json` repeats representative 64/128/256 workloads on the final verified route. Final representative cold/warm wall times: 64q 1.261/0.564 s; 128q identity stress 3.137/1.645 s; 256q higher-amplitude variant 18.224/4.336 s (earlier pre-final repeat 4.243/2.857 s; substantial shared-host variability). The expanded 128q stress is independently verified with 45,094 formal polynomial product operations. All numerical results are unchanged within exact arithmetic.

- 64 wires: 1,130 gates including 256 distant CNOTs, 288 H paths / 64 terminal rank / 224 free paths, width 3, 128 meaningful independent amplitudes. Every one of 63 core cuts entangled; R13 temporal refuses under both same 4,096-table cap and its default cap.
- 128 wires: 2,266 gates and 512 distant CNOTs, 576 H / 128 rank / 448 free paths, width 3, all 128 references >1e-9, largest 3.91e-5, max absolute error 2.03e-18 and relative <6.3e-14. All 127 core cuts entangled. R13 default refuses live cap.
- 128 wires with additional **433 dense parity gates** (15 T phases from all nonzero combinations of four independent dispersed masks): exact count of active parities is 0 or 8, so the inserted block is a mathematical identity. The surrounding 2,266-gate circuit is genuinely nontrivial. Legacy affine *factored* phase construction cap refuses; the verified multilinear form cancels the 15 wide parity factors, restoring width 3 for all 448 free variables. 128 independent MPS amplitudes max error 2.03e-18. This deliberate identity stress is not a claim that arbitrary dense interactions disappear.
- 256 wires full middle phase: 4,538 gates, 1,152 H / 256 rank / 896 free paths, width3; 128 amplitudes matched, only 12 references >1e-9, max abs error1.82e-22, explicitly not a high-amplitude panel.
- 256 wires stronger nonzero-amplitude reference variant: 4,410 gates; middle T layer on alternating wires, H/T/H rotations retained, **all 255 cuts remain entangled** (minimum entropy ~.233 bits). 128 references >1e-9, largest 1.023e-7, max abs ≤9.45e-21, max relative ~1.04e-13. R13 default refuses. R14 contracts width3 despite 896 free variables (2^896 formal histories per target) without history enumeration. This is a structured exact circuit basis-query capability, not a 256-logical-qubit fault-tolerant machine.

Eight focused tests cover 24 seeded full exact-state comparisons including CCX and arbitrary computational basis initials, 10,240 exhaustive small phase evaluations, big-integer and destructive-cancellation controls, dense parity identity admission under tiny table cap, output-certificate tampering, high-width negative refusal and fallback CLI, independent polynomial tampering and preflight caps. Root separately checked 24 fresh mixed circuits and 32 inverse-control input basis states with dense reference; its receipt is separate.

## Reproduction

Copy `overlay/src/axiom_gtc/*.py` onto verified `axiom-gtc-r13/src/axiom_gtc/` (or use a disposable source copy). Existing R13 dependencies + NumPy suffice; no new native binary, third-party model or package. Commands from checkpoint root:

```sh
cp -a AXIOM-R13/axiom-gtc-r13/src r14-replay-src
cp r14-simulator/overlay/src/axiom_gtc/*.py r14-replay-src/axiom_gtc/
PYTHONPATH=r14-replay-src python r14-simulator/run-tests.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r14-replay-src python r14-simulator/benchmark.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r14-replay-src python r14-simulator/selected_timing.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=r14-replay-src python r14-simulator/final_large.py
PYTHONPATH=r14-replay-src python -m axiom_gtc.affine_path_cli r14-simulator/example.json
```

If the packaging root already includes `axiom-gtc-r13`, use that snapshot instead of the R13 extraction path. `final_large.py` performs 64-wire, 128-wire identity stress and 256-wire higher-amplitude variant. Exact CLI returns symbolic cyclotomic integer coefficients and dyadic denominator, not only decimal values.
