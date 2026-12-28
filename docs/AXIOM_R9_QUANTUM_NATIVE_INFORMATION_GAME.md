# AXIOM R9 — quantum-native recurrent memory, information and arithmetic games

## Question and experimental boundary

Can we move beyond the classical causal Transformer with one replaced
quantum feature layer? This research independently implements and tests
quantum-style state evolution, coherent memory, selective measurements,
modular Fourier representations and a finite adversarial probe game.
It is classical simulation of small quantum registers, not physical
quantum hardware or unrestricted 64-qubit simulation. The prior R6
hybrid and existing accepted models are unchanged.

### Three successive quantum-native architectures

1. **Open recurrent channel.** For token y, use the noncommuting unitary
   U_y = D(a_y) F† D(b_y) F, with trainable real phases. Propagate
   rho_t = (1-r_y) U_y rho_(t-1) U_y† + r_y |phi_y><phi_y|.
   The exact bounded mixture of last-reset pure histories replaces the
   dense density matrix during training. A unitary followed by a valid
   POVM predicts the next token via the Born rule. Extra register
   dimensions are distributed uniformly among outcome categories, avoiding
   padding-specific vocabulary priors.
2. **Selective quantum instrument.** Let E_(y,j) be positive effects with
   sum_y E_(y,j)=1. Use K_y = U_y diag(sqrt(E_y)) V. Because
   sum_y K_y† K_y=I, the same operator family predicts the outcome and
   updates the pure conditional state K_y psi / ||K_y psi||. This is
   a measurement-conditioned memory update, with no Transformer or
   learned classical output logits.
3. **Controlled quantum instrument.** Preserve a small coherent hidden
   memory after the classical label has been observed. Each previous
   token y has a conditional instrument K_(z|y)=U_z sqrt(E_(y,z)) W_y.
   The completeness relation holds for every y. This allows token-specific
   prediction while retaining coherent memory in a smaller latent register.
   The full effect tensor and low-rank factorized effect tensor are trained
   against matched classical Bayesian/stochastic instruments.
   Factorization increases hidden dimension to 16 or 17 with roughly
   the same trainable parameter count, not the same Hilbert-space capacity.
   The controlled and classical GRU residual arms receive the identical
   **training-only** bigram prior.

The dephased controls remove cross-step coherence and apply the exact
magnitude-squared transition maps. Some nominal phase parameters become
unidentifiable under dephasing, so parameter counts are nominal rather
than an equality of effective degrees of freedom.

Information theory is operational: proper log loss, predictive entropy,
conditional Born probabilities, density trace/purity and uncertainty.
The reported context-information quantity is H(mean p)-mean H(p) for
the empirical predictive distribution; it is not quantum mutual
information or entanglement entropy. Game-theoretic training is an
exponentiated-gradient opponent over early/middle/late history groups,
with a uniform floor, minimizing a changing weighted log loss. It does
not prove equilibrium or general robustness.

## Character-language results

The same historical corpus and chronological 70/15/15 partition are
used; 20,324 held-out targets per seed. The new models are trained from
scratch on the same batch schedules (600 updates, 16 contexts x24
characters per step), Adam with a common learning-rate schedule and
checkpoint selection by validation log loss. The earlier R6 model was
larger and fine-tuned, so it is only a historical reference. Timing was
collected in separate single-thread processes during concurrent research;
it is not a rigorously isolated equal-wall-time admission test.

| Architecture | Seed 942101 PPL | Seed 942102 PPL | Trainable parameters |
|---|---:|---:|---:|
| Quantum channel, composite 30 | 10.264 | 10.021 | 3,387 |
| Quantum channel, prime 31 | 10.072 | 10.196 | 3,499 |
| Quantum channel, composite 32 | 10.163 | 10.115 | 3,611 |
| Prime 31, adversarial group game | 10.256 | 10.331 | 3,499 |
| Prime 31, dephased | 10.454 | 10.464 | 3,499 nominal |
| Classical probability channel | 12.912 | 14.030 | 3,499 |
| Classical GRU | 6.758 | 6.712 | 3,483 |
| GRU group game | 6.969 | 6.942 | 3,483 |
| Quantum selective instrument | 16.670 | 16.715 | 3,472 |
| Dephased selective instrument | 13.423 | 13.109 | 3,472 nominal |
| Classical selective instrument | 13.921 | 14.673 | 3,472 |
| Controlled coherent instrument (4 memory) | 9.201 | 9.235 | 3,356 |
| Controlled dephased (4 memory) | 9.240 | 9.236 | 3,356 nominal |
| Controlled classical (4 memory) | 9.240 | 9.236 | 3,356 |
| GRU with same training-only bigram prior | **6.309** | **6.335** | 3,483 |

Memory-enlargement pilot (400 updates, one seed only):
factorized 16-state and 17-state quantum controlled instruments both
produce perplexity about 9.24, as do the matched dephased/classical
controls. The matched prior GRU reaches approximately 6.62. Increasing
the coherent memory register alone does not improve the result.

The coherent channel modestly outperforms its dephased counterpart but
remains materially worse than the GRU. The selective instrument shows
collapse toward the vocabulary marginal (20.04% accuracy); the
controlled measurement architecture helps but remains close to a bigram
model. The simple game objective does not reliably improve worst-group
log loss. No consistent prime-specific benefit or quantum LLM quality
advantage is established. No candidate replaces the R6 benchmark.

## Independent generated sequence tests

The teacher uses independent NumPy dense quantum evolution or normalized
classical stochastic transitions; students train on identical soft target
distributions. Three fresh generated process families (measurement
instrument with random unitaries, unstructured quantum reset channel,
classical stochastic process), two independent initializations,
300 training updates, 12-token contexts and held-out 12/36-token
sequences. The instrument teacher is structurally favorable to quantum
instruments, though its QR unitaries are not constrained to the student's
diagonal-Fourier form. Lower excess KL is better; all models are finite
classical simulations.

| Teacher, mean two-seed short-context KL | Quantum instrument d7 | Dephased d7 | Classical GRU |
|---|---:|---:|---:|
| Quantum instrument | 0.05891 | 0.05369 | 0.05107 |
| Unstructured quantum reset | 0.10168 | 0.09661 | 0.09225 |
| Classical stochastic | 0.01276 | 0.00837 | 0.00189 |

The fresh longer sequence tests similarly do not establish consistent
coherent-model superiority. A model's quantum mathematical validity is
not the same as trainability or accurate estimation from finite data.
There is no physical quantum advantage claim.

## Number theory: exact arithmetic Fourier replay

Composite dimension 30 factors into pairwise-coprime 2,3,5. CRT
residue mapping, local Fourier transforms, and the modular frequency
permutation were independently checked against the ordinary unitary
DFT and its gradient. On the two actual trained dimension-30 models,
the replay preserves **40,648/40,648 next-character predictions**;
maximum FP32 probability error 1.79e-7. The CRT route is slower
(0.30–0.36x native throughput) at this small dimension and remains
experimental. Actual mixed memory trace errors are <=1.2e-7; tiny
negative eigenvalues (~-4.6e-8) reflect FP32 roundoff, not a negative
physical density operator. The independent binary64 density and Kraus
replays validate the exact model within numerical tolerance.

## A more successful synthesis: quantum discrimination by an arithmetic game

Unknown simulated U_(a,b,c)=D_(a,b) F D_(c,0) on dimension n, with all
three modular integer parameters in {0,1,2,3}. The 64 hypotheses,
fixed catalog of probes and measurement bases, and identical uniform
measurement corruption (0.04) are given to all policies. The evaluator
independently calculates actual dense unitary Born probabilities;
maximum discrepancy with FFT hypothesis probabilities is in the receipt.
Observationally identical hypotheses are merged, never arbitrarily
distinguished.

Bayesian information gain selects the experiment maximizing mutual
information about the hypothesis. Weighted risk minimizes posterior
pair-affinity. Pure minimax chooses a probe against the least separated
plausible pair. Pure minimax fails notably on composite dimensions
because every single experiment leaves some pair indistinguishable.

The **mixed zero-sum measurement game** maximizes the worst pair's
mean squared Hellinger separation over a distribution of probes:
max_w min_pair sum_e w_e (1 - Bhattacharyya(P_e,i, P_e,j)).
A linear program computes the probe distribution; the independently
replayed dual distribution over pairs certifies the numerical saddle
value with gap <=1e-8. For n=7,8,11,12, the best pure probe's worst
separation is essentially zero; the mixed values are 0.11461, 0.08146,
0.11464, 0.11610. This is a finite probe result, not a theorem about
all cryptographic or physical quantum systems.

| Dimension | Fixed median capped shots | Information median | Weighted-risk median | Weighted-risk final accuracy |
|---|---:|---:|---:|---:|
| 7 | 33 | 14 | 14 | 128/128 |
| 8 | 40 | 18 | 16 | 128/128 |
| 11 | 35 | 16 | 16 | 128/128 |
| 12 | 25 | 12 | 12 | 128/128 |

Every simulated trial consumes the 40-shot maximum for final accuracy;
the median is the first 99% posterior confidence crossing, capped at
40, not the actual number of observations taken. The first outcome
panel had zero incorrect confidence crossings for weighted-risk.
A separate fresh outcome panel reproduced 512/512 final accuracy for
weighted-risk and the combined exploration/entropy hybrid policy;
there were two and four incorrect early confidence crossings,
respectively. The mixed saddle strategy repairs the pure-minimax
degeneracy but does not uniformly beat entropy or posterior risk on
empirical shot efficiency. Planning also costs more CPU than fixed
probe ordering. There is no universal prime advantage.

This is the strongest demonstrated combination of information theory,
game theory and number theory in R9. It applies to quantum **experiment
selection and circuit identification**, not language-model superiority.

## Verification and reproducibility

55/55 scoped local regression tests passed including independent dense
density-matrix replay, explicit Kraus completeness, noncommutation,
causality, finite-difference gradients, CRT gradients, and the earlier
R6/R7/QEC regressions. All model weights and receipts remain separate
experimental artifacts. Default production, R6 hybrid, competition
submission and physical QEC code remain unchanged.

Evidence:
- [Channel language receipts](evidence/axiom-r9-quantum-channel/language-receipt.json)
- [Selective instruments](evidence/axiom-r9-instrument/language-receipt.json)
- [Controlled instruments](evidence/axiom-r9-conditional/language-receipt.json)
- [Factorized pilot](evidence/axiom-r9-factorized-pilot/language-receipt.json)
- [Fresh synthetic teachers](evidence/axiom-r9-synthetic/synthetic-receipt.json)
- [CRT replay](evidence/axiom-r9-quantum-channel/crt-receipt.json)
- [First probe game](evidence/axiom-r9-quantum-channel/probe-game-receipt.json)
- [Mixed probe game and dual witness](evidence/axiom-r9-quantum-channel/mixed-game-receipt.json)
- [Regression tests](evidence/axiom-r9-quantum-channel/local-tests.txt)

Reproduce from repository root with PyTorch 2.8 CPU, NumPy/SciPy,
single-thread numerical libraries and saved seeds. The commands in the
benchmark scripts accept named arms and output directories. Both the
factorized single-seed fci16 initial pilot and remaining pilot arms are
retained; the original first attempt stopped on a memory-dimension guard
at 17, corrected to allow up to 32 without changing the prior result.

Conclusions: retain the R6 hybrid for language; do not promote the
experimental quantum-native channels as better language models. Further
work should improve measurement instrument learnability and quantum
memory expressiveness with independent fresh corpora, parameter/compute
matching and hard negative controls. The verified guided-measurement
strategy is immediately useful as a bounded research component in
quantum-circuit identification and compiler experiments.

A simple training-only smoothed trigram control on the continuous held-out
character segment achieves perplexity 5.784 (44.71% accuracy); its
context reset convention differs from the fixed 24-character recurrent
blocks. The prior-GRU reaches mean 45.03% top-1 accuracy. The conditional
quantum 4-memory model reaches mean 31.78%, so the experimental native
language architectures are expressly **not** admitted as replacements.
