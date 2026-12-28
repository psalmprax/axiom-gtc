# AXIOM-IR R7 — mathematical obligation geometry and learned proof routing

## Hypothesis

The preceding R6 continuum-phase language-model layer trained successfully
but did not establish superiority over classical controls. Rather than
add more phase parameters, this research asks whether the **representation
of mathematical relationships** is the limiting factor. The R7 experiment
is a formal constructive-propositional proof specialist in the existing
STEM system, not a general natural-language LLM benchmark.

### Proof geometry

A proof obligation is a finite typed hypergraph over the subformulas of
the current context and goal. Local rules (assumption, conjunction
projection/formation, implication application, disjunction injection,
identity and false elimination) are hyperedges. Each admitted derivation
carries an explicit proof term. Positive constructor costs make
min-plus relaxation well-founded, so the cheapest derivation tree within
this restricted grammar can be computed by fixed point or positive
hypergraph Dijkstra settlement. Neither method treats an unreachable
formula as false or impossible. General implication introduction and case
elimination still require the external verified search.

The new ranker first replaces the redundant child-average/maximum
coordinates with a 26-coordinate certificate-distance signature,
preserving exactly 59 inputs. A second architecture fuses all 59 original
structural features with 26 geometric coordinates, then reduces its
hidden width from 32 to 23 to keep the learned parameter budget comparable
(2,210/2,211 parameters vs 2,224/2,225 original).

The new listwise objective minimizes the expected log-cost regret across
an entire legal action set, jointly with a soft cost-target distribution
and score calibration. It does not merely imitate a particular proof.
Four controlled feature layers (RY/CX, 8-wire phase, 64-wire phase,
matched classical trigonometric/GELU) keep the rest of the body and search
equal. The pairwise experiment also includes an interference-free product
ablation. The 64-wire phase model uses R6's 16 shared phase parameters;
it does not simulate arbitrary physical faults or claim quantum advantage.

The chart can also offer a proof shortcut with an independent typed
certificate. Every shortcut is charged the full proof-constructor count,
rather than being treated as zero expansion work; this **mixed work
counter** is conservative but not identical to the original pure
proof-state expansion counter. Common root-scope subproofs may be hoisted
into let-bindings, weakening indices without capturing local assumptions.
The independent proof kernel checks every returned term.

## Dataset and provenance

Historical training traces plus 156 successful augmented witness traces
gave 416 training roots and 7,066 pairwise examples. Validation used 118
roots/2,006 pairs with canonical state deduplication. Augmentation families
were existing structural templates; three new panels used eight separate
certificate-authored proof skeletons, including nested bridges, higher-order
implications, branch convergence, shared results and contradictions.
Positive cases were generated from independently type-checked proof
terms, not selected by solver success. Negative cases carried finite
Kripke countermodels. No evaluation witness or expected label enters
scoring, policy selection or proof construction.

Original panel: 192 positives and 48 negatives. Before any rollout, a
supplementary alpha-canonical audit found three prior independent-panel
negatives; the fresh aggregate excludes these explicitly named old
cases (the full receipt retains them as historical controls). Second
panel: 96 positives/24 negatives, excluding all supplied historical
roots, generated training/validation witness roots and first-panel roots.
Third panel: 64 positives/16 negatives, disjoint from both previous
panels, original training/validation and accessible prior panels.
Total fresh roots: **352 constructive proofs and 85 certified
countermodels**. This is fresh under the documented syntactic
alpha-renaming test, not a claim that no logically equivalent theorem
has ever appeared.

## Learning results

The pairwise 59-coordinate phase ranker achieved validation accuracy
95.16% / 94.97% on two seeds vs 93.52% / 93.17% for original-feature RY.
The same-geometry classical trig model achieved 94.77% / 94.92%;
geometry-product ablation also reached 94.87% / 95.01%. The fusion
representation reduced identical conflicting-label feature pairs from
15 to 9; replacement geometry alone increased them to 22. In the listwise
experiment the 8-wire phase model achieved 93.90% / 94.95% validation
top-action accuracy and mean log-regret 0.04711 / 0.04344.
Matched classical GELU achieved 94.25% / 94.08% and lower regret
0.03820 / 0.03903. Thus geometry helps and phase is competitive, but
a phase-specific quality advantage is not consistently established.

| Verified proof search | First panel (192 positive) | Second (96) | Third (64) |
|---|---:|---:|---:|
| Independent symbolic, 128-node cap | 190 | 91 | 63 |
| Phase + certified chart, cap 128 | 192 | 96 | 64 |
| Classical + certified chart, cap 128 | 192 | 96 | 64 |
| Phase + certified chart, cap 64 | 191 | 96 | 64 |
| Phase + certified chart, cap 32 | 190 | 94 | 64 |

First-panel rows use validation-selected pairwise models; second and
third use validation-selected listwise models. On the first panel's
same-rollout 32-node comparison, structural ordering proved 182, geometry
ordering 188, and a phase-wide seed proved 189 with 2,365 positive
expansions vs structural 2,579. The best exploratory listwise phase seed
proved 191, but seed selection from validation is not the same as
picking the best test number. Both selected certified systems proved
352/352 positives at cap128, **8 more than independent symbolic across
the three independent panels**. All 85 fresh negative countermodels
were regenerated and independently checked; no invalid theorem was
certified.

## Efficiency and admission

- Hypergraph Dijkstra settlement matched fixed-point shortest costs and
  independent witness checks on 500 random contexts. On the second
  panel, actual plain phase proof trace and node count stayed identical,
  with median 1.14x speedup.
- Cost-only unordered-context feature signatures plus NumPy/native phase
  scoring gave small numerical score differences. Unguarded scoring
  changed three action orderings and failed exact proof-trace admission,
  even though solve count/work were unchanged. A 1e-5 near-tie guard
  re-evaluates sensitive groups via the original Torch scorer. On two
  independent panels, all four guarded phase/classical routes preserved
  the exact full proof trace. Phase speedup 1.50–1.66x; classical
  1.47–1.50x, compared with each model's original feature/Torch route.
  This is empirical admission on the tested panels, not a global FP bound.
- Third-panel fixed symbolic-first fallback reserves 75% of the budget
  for a compact certified chart. At cap128 the deterministic geometry
  fallback solved all 64 in 0.048s compared with 0.125s for always
  using the compact geometry route (2.60x). Pure symbolic was faster
  (0.014s) but missed one proof. A prior validation-selected policy
  selected pure symbolic and missed five second-panel proofs; retain
  this negative result. At lower caps the fallback can reduce coverage
  versus always using chart, so no universal router is promoted.
- Whole-runtime geometric routes remain slower than pure symbolic on
  many cases. Phase superiority is not established; all improvements
  are opt-in. The existing causal language-model checkpoint, original
  rankers, and DQI submission remain unchanged.

## Independent formal verification

Lean 4.19.0 independently kernel-checked **10,129 exported theorem
declarations**, including identical theorem/term bodies with different
names. There were 1,470 distinct declaration bodies; deduplication was
exact, not based on formula similarity. The initial monolithic file
exceeded Lean's stack; splitting into 23 bounded chunks with larger
worker stack resolved it. All 23 chunks passed, no sorry/admit/axiom
tokens were accepted. Finite negative models were separately verified
by the independent Kripke checker. The scoped regression suite passed
47/47 tests.

## Evidence and reproduction

- [Pairwise fresh summary](evidence/axiom-ir-r7-proof-geometry/summary.json)
- [Listwise fresh summary](evidence/axiom-ir-r7-listwise/summary.json)
- [Second-panel summary](evidence/axiom-ir-r7-portfolio/summary.json)
- [Third-panel summary](evidence/axiom-ir-r7-native/summary.json)
- [Guarded exact-trace replay](evidence/axiom-ir-r7-native/guarded-replay.json)
- [Lean kernel receipt](evidence/axiom-ir-r7-portfolio/lean-kernel-receipt.json)
- [Scoped regression receipt](evidence/axiom-ir-r7-native/local-tests.txt)

All learned weights, original sealed panels, compressed detailed per-case
receipts, and Lean certificates are preserved. Restore exact uncompressed
receipts and proof declarations using `benchmarks/restore_r7_receipts.py`
against each evidence directory; the SHA-256 check must pass first.
Each benchmark uses explicit seeds. Commands from repo root (PyTorch
2.8 CPU, NumPy 2.3.5, existing R6 native library):

```sh
export PYTHONPATH=src:benchmarks:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/stem_phase_geometry_r7.py --out docs/evidence/axiom-ir-r7-proof-geometry
# Preserve prior-overlap-audit.json; it is the predeclared historical exclusion.
python benchmarks/stem_phase_geometry_listwise_r7.py --pairwise docs/evidence/axiom-ir-r7-proof-geometry --out docs/evidence/axiom-ir-r7-listwise
python benchmarks/stem_phase_geometry_portfolio_r7.py --pairwise docs/evidence/axiom-ir-r7-proof-geometry --listwise docs/evidence/axiom-ir-r7-listwise --out docs/evidence/axiom-ir-r7-portfolio
python benchmarks/stem_phase_geometry_native_r7.py --pairwise docs/evidence/axiom-ir-r7-proof-geometry --listwise docs/evidence/axiom-ir-r7-listwise --portfolio docs/evidence/axiom-ir-r7-portfolio --out docs/evidence/axiom-ir-r7-native
python benchmarks/verify_r7_native_guard.py --listwise docs/evidence/axiom-ir-r7-listwise --panels docs/evidence/axiom-ir-r7-portfolio/sealed-second-panel.json.gz docs/evidence/axiom-ir-r7-native/sealed-third-panel.json.gz --out docs/evidence/axiom-ir-r7-native/guarded-replay.json
```

This establishes an independently verified, more capable mathematical proof
specialist. It does not establish a general LLM reasoning advantage,
universal equation discovery, physical quantum speedup, a stronger QEC
code, or a narrower DQI decoder.
