# Mathematical training curriculum for AXIOM-GTC

The quantum-hybrid research language model should be trained progressively
on mathematics, with explicit executable or formal verification rather than
relying on free-text plausibility. The curriculum below separates trained
pilot material from future research. It is not a claim that every branch
of mathematics can be mastered by a single small model.

| Track | Curriculum | Verification or benchmark | Current coverage |
|---|---|---|---|
| Arithmetic | Integer/rational arithmetic, carry, borrow, multiplication, division | Exact independent integer and Fraction results | Earlier recurrent benchmarks |
| Elementary number theory | Divisibility, gcd, modular arithmetic, modular inverse, congruences, primes | Exact integer certificates | gcd and remainder in this pilot |
| Algebra | Equations, inequalities, polynomials, roots, factoring, rational expressions | Substitution, exact symbolic comparison and counterexamples | linear root, quadratic discriminant; earlier rational equations |
| Linear algebra | Vectors, matrices, determinant, rank, inverse, eigensystems, SVD, tensor algebra | Exact and numerical residuals, independent implementations | dot product and 2×2 determinant |
| Geometry | Euclidean, coordinate, solid, differential and algebraic geometry | Exact coordinates, constructions, invariants, symbolic proof | slope, squared distance, triangle/trapezoid areas, sphere volume divided by π |
| Trigonometry and complex numbers | Identities, periodic functions, roots of unity, complex analysis | Exact identities and independent complex arithmetic | tangent from opposite/adjacent lengths |
| Calculus | Limits, differentiation, integration, chain/product rules, multivariate calculus, series | Independent SymPy differentiation/integration, theorem/domain checks | monomial first/second derivatives, integral, chain rule, partial derivative |
| Differential equations | ODEs, stability, PDEs, boundary value problems | Analytic residual, convergence, independent numerical solvers | one explicit Euler update only |
| Probability | Discrete/continuous distributions, conditional probability, stochastic processes | Exact combinatorics, simulations, calibration | independent joint and complement probability |
| Statistics | Estimation, uncertainty, regression, inference, time-series, experimental design | Independent holdouts, confidence calibration, bias checks | mean, population variance; earlier scientific regression |
| Discrete mathematics | Combinatorics, graphs, logic, algorithms, complexity | Exact combinatorial search, proof certificates | pair combinations, ordered triples |
| Optimization and numerical analysis | Constrained optimization, numerical approximation, error bounds, stability | Optimality certificates, independent solvers | quadratic vertex only |
| Mathematical physics | Classical mechanics, thermodynamics, electromagnetism, waves, quantum information | Units, conservation, experimental tests, independent simulation | kinetic energy, spring energy, heat, density, ideal gas pressure |
| Abstract algebra | Groups, rings, fields, modules, representation theory | Formal axioms and machine-checked proof objects | Future |
| Topology | Point-set, algebraic topology, homology, homotopy | Formal definitions, counterexamples, verified finite invariants | Future |
| Real and functional analysis | Convergence, continuity, metric/Banach spaces, measure, integration | Formal theorem verification; independent counterexamples | Future |
| Differential, arithmetic and tensor geometry | Manifolds, tensors, schemes, comparison maps and geometric computation | Exact certificates and proof engines | Existing AXIOM-GTC research is separate from LLM training |
| Mathematical logic and proof | Propositional/first-order logic, induction, proof planning | Lean or another independently checked proof kernel; no self-certification | Future |
| Applied scientific discovery | Symbolic regression, uncertainty, model selection, equation discovery | Real observations, held-out tests and independent experiments | Earlier research sidecar, no validated novel physical law |

Order: exact arithmetic → executable operation plans → symbolic transformations
and reusable proofs → advanced numerical and formal tasks → independently
verified scientific discovery. Every promotion should use held-out domains or
structures, equally sized classical and strong symbolic controls, actual
runtime/compute, invalid-input abstention and independent verification.

## First broad curriculum pilot

Thirty controlled problem families across twelve domains with a larger
custom token vocabulary. The model learns to generate role-based postfix
calculation programs from compact mathematical keyword prompts, not final
numbers. The supplied quantities have shuffled slot names and are bound
by a deterministic parser; numerical assignments are independent of plan
generation. Training has 1,800 prompts, validation 240, test 360; argument
binding mappings are disjoint within each task, and held-out prompts use
reordered known keywords. Every test plan is evaluated on three newly
drawn numerical assignments (1,080 numeric checks/model).

The two-block 48-dimensional model uses the existing sparse-anchor simulated
8-qubit feature circuit, with a near-parameter-matched classical FFN.
Both trained from scratch with the same vocabulary and matching update
counts; 25 epochs, batch 24, context 40, validation NLL checkpoint selection.
Independent exact formula references check numeric execution. In addition,
an executable learned arithmetic test uses the stored carry/product model
checkpoints to run predicted plans at predetermined held-out prompts, with
no canonical-plan fallback. This does **not** solve arbitrary natural-language
questions, unseen theorem families, topology, full ODEs, or full university
mathematics. All tested problem families are known to the training set.

## Observed results

| Seed | Model | Original programs /360 | Original calculus /60 | Canonical programs /360 | Canonical calculus /60 | Numeric checks /1080 |
|---|---|---:|---:|---:|---:|---:|
| 261247 | hybrid | 284 | 12 | 360 | 60 | 1080 |
| 261247 | classical | 272 | 19 | 360 | 60 | 1080 |
| 261248 | hybrid | 274 | 24 | 360 | 60 | 1080 |
| 261248 | classical | 277 | 18 | 360 | 60 | 1080 |

### Root cause of calculus failures and corrective experiment

Raw prompts use three known keywords in two training permutations, a
third validation permutation, and a fourth heldout permutation; hidden
variable-role assignments are also shuffled. Raw hybrid scores 284/360 and
274/360 plans, while classical scores 272/360 and 277/360. Calculus monomial
first derivative, second derivative and integral were 0/12 in every model.
A generic reversal of the three held-out keywords (restoring an original
training permutation) changes **no weights or numeric inputs**, yet all
four models get 360/360 plans and 60/60 calculus. Wrong raw predictions
include missing exponent operations and references to roles not provided.
This identifies keyword position sensitivity, not a failure of learned
integer arithmetic.

Fix: canonicalize the explicitly unordered keyword list and role-binding
pairs by a generic sort without task-specific lookup. Dedupe the original
two equivalent training permutations: 900 distinct training prompts,
240 validation, 360 test. Retrain 15 epochs (570 optimizer updates) versus
the original 25 epochs (1,875 updates), preserving disjoint slot mappings.
Both hybrid and both classical models get 360/360 plans and all 1,080
independent numeric checks on the canonical test. Model parameters:
51,881 hybrid, 51,867 classical. Hybrid 18.25/19.40 seconds versus
classical 11.94/11.27 seconds active optimizer time. These are bounded
known-family results: no general quantum training advantage. Canonical
sorting is appropriate ONLY for the explicitly unordered keyword protocol,
not ordinary prose or noncommutative mathematical expressions.

### Calculus-specific composition

A separate smaller hybrid/classical experiment learns the 24 complete
local differentiation rewrite prompts (12 local rule types × two target
variables). Model outputs construct derivative expressions with child and
child-derivative placeholders; recursively apply learned rule predictions
to 96 unseen generated expression trees, 24 at each depth 2–5. The host
constructs SymPy expressions but never calls SymPy differentiation during
inference. The independent SymPy derivative and symbolic simplification
check the outcome. Both architectures and both seeds achieve 24/24 local
rules and 96/96 unseen tree derivatives. All rules are in training;
new combinations of those rules are evaluated, not unseen theorem/rule
families. The generator includes addition, subtraction, products, quotients,
integer powers, sin/cos, exponential and log. No general symbolic integration,
arbitrary PDEs, or proof of domain singularities is claimed.

### QEC execution

Actual canonical hybrid model for second derivative, squared distance,
kinetic energy and determinant produces all four correct plans. Replayed
on the selected 64-data/12-logical simulator with host's ideal syndrome
recovery at fixed physical X1/Z3 and X5/Z3 weights; both panels preserve all
four exact generated programs across 21,280 recoveries each (42,560 total).
No physical syndrome extraction, hardware, logical gadget compilation,
or quantum training benefit is established.

### Reproduce

Linux x86-64 CPU, Python 3.12, PyTorch 2.10.0+cpu, NumPy and optional SymPy:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_advanced_curriculum.py \
  --out /tmp/advanced.json --checkpoint-dir /tmp/advanced-checkpoints
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_advanced_prompt_audit.py \
  --receipt /tmp/advanced.json --out /tmp/audit.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_advanced_canonical.py \
  --out /tmp/canonical.json --checkpoint-dir /tmp/canonical-checkpoints
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python \
  benchmarks/stem_calculus_rewrite.py \
  --out /tmp/rewrite.json --checkpoint-dir /tmp/rewrite-checkpoints
```

All prior benchmark sources, native model binaries and QEC candidate code
remain unchanged. Next tasks: genuine sentence parsing with semantic order,
novel combinations of mathematical operators and held-out task families,
symbolic integration, differential equations beyond a single Euler update,
formal proofs and experimental physics checks.

### Learned arithmetic execution (end-to-end selected programs)

Predetermined first test prompt per task (30 per model, no selection for
correctness) was evaluated through the stored learned carry/product models
rather than the independent Fraction executor. Raw hybrid got 23/30 and
24/30; raw classical 22/30 and 24/30. After canonicalization, all four model
combinations obtained 30/30 exact rational answers, zero abstentions.
The learned arithmetic executor receives the emitted plan and bound
quantities, never the canonical task plan; the task-specific formula is
used only to independently compare the result. This is bounded exact
calculation, not a fully general LLM or a quantum speed claim.
