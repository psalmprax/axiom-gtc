# Virtual Frame R1: structured exact classical quantum computation

## What exists

A runnable exact projective Clifford+T circuit simulator with 1–256 software qubits, not a physical quantum computer. Exact arbitrary-target circuit simulation on unstructured high-magic states remains exponentially hard; this engine explicitly rejects support/coefficient/gate budgets instead of approximate or silently truncated output. It does not expose absolute complex amplitudes because the inverse Clifford tableau does not track the global phase. It does provide exact computational-basis probabilities, exact Hermitian Pauli expectations, and seeded computational-basis samples. The exact output ring is Z[ω]/(ω^4+1) with a dyadic denominator, ω=e^(iπ/4): a result {"coeffs":[a,b,c,d],"exp":e} denotes (a+bω+cω²+dω³)/2^e. Numeric complex conversion is optional. Exact comparisons and branch decisions use arithmetic in Q(sqrt(2)), not floating-point probability thresholds.

Three separately named backends:
- **frame** — bit-packed inverse Clifford frame plus exact sparse cyclotomic active coordinates. H/S/X/Y/Z/CX/CZ/SWAP update the inverse frame only. T/TDG use exact conjugated Pauli sums; CCZ uses its three-Z projector identity; CCX via H-CCZ-H. Uniform stabilizer readout from a single frame basis coordinate derives exact affine parity constraints; disjoint Pauli translations during measurement are absorbed into a Clifford rotation instead of expanding state support. Overlapping projections use exact unnormalized coefficients; the norm carries branch weights.
- **factored** — retains an exact tensor product of disjoint frame-coordinate factors. A non-Clifford Pauli sum merges only factors whose local action is non-eigen on the initial product state. Each whole Pauli term, including products of CCZ projectors, is reduced separately against omitted eigenfactors. This avoids an invalid simplification across noncommuting local Pauli operations. Before Cartesian merge allocation, budgets bound factor support and aggregate entries. Separate coefficient caps and exact rollback apply. Independent singleton output readout precomputes exact local probability ratios, and fair bits are sampled in packed random bitstrings.
- **components** — separate opt-in class/module extending factored readout. A bipartite graph of inverse-Z observables and state-factor masks identifies independent measurement components. For each admitted component (default max 8 measured variables, total outcome entries 4096), compute exact joint output probabilities by Walsh-Hadamard of its commuting Pauli-product expectations. Cache immutable outcome tables at the exact gate step; weighted draws use exact algebraic probability boundaries; uniform power-of-two support uses random bits. If any component/table cap is exceeded, fall back to the existing exact sequential projection implementation. No thresholded weak coupling or ignored edges.

The new architectures are related to prior art, not claimed globally novel: near-Clifford compilation and stabilizer decompositions (Bravyi/Gosset https://arxiv.org/abs/1601.07601), stabilizer rank/tensor approaches (https://arxiv.org/abs/1808.00128), Clifford-augmented MPS (https://arxiv.org/abs/2412.17209), Clifft (https://arxiv.org/abs/2604.27058), LIMDD (https://arxiv.org/abs/2108.00931), and stabilizer tensor-network limits (https://arxiv.org/abs/2612.05603). This is an independently authored exact bounded implementation using integer cyclotomic arithmetic, transparent resource rejections, and explicit component-readout certificates/receipts. No physical quantum-device claim, no cryptanalytic objective.

## Run it

From repository root using its Python environment:

    PYTHONPATH=src python -m axiom_gtc.exact_frame_simulator examples/exact_frame/ghz-128.json
    PYTHONPATH=src python -m axiom_gtc.exact_frame_simulator examples/exact_frame/magic-product-128.json
    PYTHONPATH=src python -m axiom_gtc.exact_component_readout examples/exact_frame/phase-bell-components-128.json
    PYTHONPATH=src python scripts/benchmark_exact_frame.py --output /tmp/vqc-replay
    PYTHONPATH=src python -m unittest discover -s tests -p 'test_exact*simulator.py'
    PYTHONPATH=src python -m unittest discover -s tests -p 'test_exact_component_readout.py'

A JSON circuit document has n, circuit (gate rows, little-endian qubit indices), backend, optional limits, and queries. Gate names H,X,Y,Z,S,SDG,T,TDG,CX/CNOT,CZ,SWAP,CCZ,CCX are supported. RZ8 in JSON means a multiple-of-π/4 Z rotation up to global phase. Queries basis_probabilities (integer or 0x hex bit strings), paulis (lists of [site,Pauli] or x/z/p masks), and optional samples/seed. Unsupported absolute-amplitude requests fail, rather than producing a misleading global phase. On resource-limit rejection the CLI exits nonzero and does not write an approximate result.

## Verified examples and exact results

| Structured state | Width | Exact record/support metric | Exact probability of all zeros | Requested samples |
|---|---:|---|---|---:|
| GHZ | 64,128 | 1 active frame coefficient | 1/2 | 64 each, all valid support |
| Product H+T | 64,128 | 128,256 stored factor coefficient entries, max factor support 2 | 2^-64, 2^-128 | 8 each |
| Phase-Bell long-range pairs | 64,128 | 32,64 independent readout components, max width 2; 128,256 probability table entries | 2^-32, 2^-64 | 64 each, all pair parity valid |

The product magic state has Cartesian frame support 2^n but only 2n stored factor coefficient entries. This is a structure-specific representation count, not a claim that arbitrary n-qubit statevectors can be stored in this space or a software RSS measurement. Exact observables (X/Y for magic, pair ZZ=1 and XX/YX=sqrt(2)/2 for phase Bell) and all small dense tests check interference, not only zeros. Sampling uses exact algebraic decision boundaries and a seeded PRNG; finite sample frequencies are statistical evidence distinct from the exact probability proof.

## Measured improvements and caveats

Matched 64/128 phase-Bell CLI comparison holds circuit, shots=64, seed, query list and source version fixed; only readout backend changes. All exact Pauli/probability outputs agree, and every sampled word obeys the correct cross-half parity. Observed one-shot local wall time including startup, compilation, queries, sampling and JSON result writing:

| Width | Sequential exact factored readout | Component exact readout | Ratio |
|---|---:|---:|---:|
| 64 | 5.3584 s | 0.17888 s | 29.96× |
| 128 | 22.2164 s | 0.19684 s | 112.87× |

These are matched improvements over our own prior exact readout on a structured family, not external-library or general-purpose superiority. Separate GHZ64/128 exact CLI runs took ~0.17/0.30s with 64 shots and exact queries; product magic64/128 ~0.19/0.26s with 8 shots each and exact queries. Each phase-Bell component has at most two physical measurement variables and a four-entry exact dyadic table. General connected graphs may exceed the readout cap or factor-merge cap; exact sequential fallback can be expensive or reject. The older source SHA and all exact input/output JSON hashes and timings are in the receipts.

External baselines pinned to official releases: Qiskit Aer 0.18.4/Qiskit 2.6.3, Stim 1.16.0. Separate comparator study used exact same selected probability/Pauli query sets with bounded memory/time. Pure Clifford Stim wins, MPS wins on several low-entanglement cases, and dense simulation wins on some randomized few-T cases. One n20/9T held-out seed exhibited 4.88× faster GTC frame queries than Aer dense, but another n20 seed ran 1.05× slower; both n16 replication seeds lost. Therefore external superiority is not robust. The verified benefit is exact heterogeneous structure exploitation and efficient structured output queries. No exact claim beyond admitted budgets and tested interfaces. See the parent comparator research archive, source hash 601ca605bd3e220adea196eb5864751a9ddfd06a3251f747b0981784c337cb6a, for the full frozen replay, numerical error and environment data.

## Validation

Own regression suite includes 24 small random mixed dense comparisons across both frame backends, exact differential test panels, Bell phase checks, arbitrary Pauli signs, 64-qubit magic structure and entangling CCX tests, transactional T/CCX/CCZ budget rejection, random pure Clifford affine support checks, biased product sampling, invalid CLI query rejection. The component suite checks 24 additional small complete distributions against independent dense numerical vectors and exact frame, forced table caps and sequential fallback, weighted sample signs, cache invalidation, 128 phase-Bell full parity, and a user-facing CLI. APEDP's separate exact oracle uses independently authored integer arithmetic, with adversarial and bounded large structured cases; consult independent receipts. This implementation preserves the restored AXIOM-IR R2.1 arithmetic/scheduling checkpoints unchanged.

Final independent APEDP component checker on frozen source SHA7cdfb3ba306e76d63716923d1894496dda3b5e102e5ed0a3a6e7caa779169e23 checked **3,032 exact full basis probabilities and 1,222 exact local table entries over 35 small circuits**, exact 128-qubit phase-Bell and biased-Bell structured distributions, sampled support, explicit width-cap fallback and cache invalidation; all passed. APEDP separately verified all 52 factorized challenger rows on source SHA601ca605bd3e220adea196eb5864751a9ddfd06a3251f747b0981784c337cb6a. These independent observations are proof/checking results on the tested circuit families and interfaces, not a universal discovery or generalized computational superiority claim.
