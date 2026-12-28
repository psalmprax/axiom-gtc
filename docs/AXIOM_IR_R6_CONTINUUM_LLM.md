# AXIOM-IR R6 — trainable continuum phase language-model experiments

## Goal

Test whether the R5 quantum-native character/phase quotient can form a
trainable language-model layer and whether increasing the modeled register
size need increase the number of learned parameters. This is a controlled
character-level Transformer experiment, not a full-scale LLM or an
experiment on quantum hardware.

### A phase-native layer

For eight hidden data angles u and 16 trainable offsets, form eight local
angles \(a_i=\pi u_i/2+\theta_i\) and eight pair angles
\(a_{8+j}=\pi u_{s_j}u_{t_j}/2+\theta_{8+j}\). Prepare the implicit state
\(U(a)|+\rangle^{\otimes n}\), where
\(U(a)=\prod_j \exp(i a_{f(j)} Z^{m_j}/2)\).
Each phase mask is a parity character. Exact binary elimination enumerates
only subsets satisfying the target Pauli character; repeated factors become
a real sin/cos polynomial. The derivative is differentiated analytically
through this exact polynomial, including trig zeros, using reverse-mode
product propagation. For the shared angle map, contributions from all gates
using the same angle are accumulated. Binary identities are exact; results
are numerical floating point.

The fixed eight-wire geometry uses two 4-cycles, eight single-site phases,
eight pair phases and 23 Pauli observables (X, Y and paired X). Four
observables have nontrivial kernel interference. The wider geometry uses
64 wires, 16 plaquettes connected by 16 bridge edges, 144 phase generators
(64 singles, 64 plaquette edges and 16 bridges), **only 16 independent
trainable offsets**, and 23 observables. The latter include remote plaquette
interference and a global X product. It represents a structured state with
2^64 nonzero basis amplitudes without allocating them, not an unrestricted
64-qubit quantum simulator. No QEC encoding or noisy recovery is applied
to this language-model layer.

Both architectures use the same 8-input / 23-output FFN shape. The whole
causal model retains 16,531 trained parameters, equal to the original
RY/CX hybrid, versus 16,555 for the fresh classical GELU control. The wider
state does not reduce learned parameter count relative to eight wires and
does not by itself provide more learned information.

### Geometry discovery and controls

A training-only greedy orthogonal multi-target matching pursuit selects 23
observable characters from 256 feasible mixed Pauli candidates, using
4,608 training targets and the residual loss gradient at the frozen trunk.
This selected 11 nontrivial interference readouts in each of two panels.
The identical selected geometry with all non-particular kernel terms
discarded is a non-quantum product ablation. A classical trig control shares
the exact same input and pair-angle parameterization, then uses eight
sines, eight cosines and seven edge-sine differences instead of character
contractions. The RY/CX control uses the existing native analytic trie.
The stronger 16-unit GELU control has 24 extra parameters. Warm RY and
classical controls retain their original trained heads where available.

## Evaluation protocol

The pinned original corpus and chronological 70/15/15 split are unchanged.
The held-out panel has 20,324 next-character targets. This corpus has been
used repeatedly in historical research, so it is a reproducible regression
panel rather than a new blind corpus. No test labels enter training or
checkpoint selection. Selection uses minimum validation NLL every 100
updates including zero. The first experiment trains only the last FFN on
three actual frozen checkpoint trunks; all fresh heads share the same
random input/output initialization when shape permits. The second runs
600 full-model AdamW updates with two distinct stored trunks; the third
runs 1,200 full-model updates with both widths and matched controls. Every
full-model arm sees the same sequence of 16 causal blocks of 24 tokens
per step (230,400 or 460,800 target presentations, respectively).
All model weights are trainable in the full model runs. The sparse-source
panel transplants the same dense last FFN to its pretrained common trunk;
a separate warm classical control uses the original smaller 11-unit head.
Training timings exclude validation, data preparation and geometry search;
equal-time validation is therefore reported separately from equal-step
held-out performance. Different warm controls are not fresh-head
architecture comparisons.

## Results: frozen-trunk, all-model and wider-state tests

| Frozen-trunk head, 600 updates | Original dense | Native dense | Independent sparse-source seed |
|---|---:|---:|---:|
| Existing frozen hybrid | 7.35940 | 7.35940 | 7.31327 |
| Phase 8 | 7.21667 | 7.21889 | 7.18998 |
| Fresh RY/CX | 7.21097 | 7.21279 | 7.18638 |
| Classical trig | 7.21222 | 7.21155 | 7.16003 |
| Classical GELU | 7.21071 | 7.21917 | 7.15408 |
| Warm RY/CX | 7.20481 | 7.20651 | not applicable |

| Full model, 600 matched updates | Original dense | Sparse-source seed |
|---|---:|---:|
| Phase 8, fixed geometry | 6.59173 | 6.53733 |
| Phase 8, selected geometry | 6.59623 | 6.54525 |
| Product-only selected ablation | 6.59273 | 6.54792 |
| Classical trig | 6.59109 | 6.52371 |
| Fresh RY/CX | 6.59282 | 6.54061 |
| Fresh GELU | 6.59172 | 6.53287 |
| Warm GELU | 6.52176 | 6.44712 |

| Full model, 1,200 matched updates (trie execution) | Original dense | Sparse-source seed |
|---|---:|---:|
| Phase 8 | 6.16348 | 6.18011 |
| Phase 64 | 6.17405 | 6.17892 |
| Fresh RY/CX | 6.16812 | 6.17460 |
| Fresh GELU | 6.16778 | 6.15906 |
| Classical trig | 6.17897 | 6.14630 |
| Warm RY/CX | 6.16180 | not applicable |
| Warm GELU | 6.12595 | 6.09368 |

All entries are held-out perplexity (lower is better). The phase design
learns and the wide register is stable, but the learned observable geometry
does not consistently beat the product-only ablation. No superiority over
classical LLMs is established. Earlier longer-trained classical checkpoints
also remain stronger than the original frozen hybrid; an improvement
against a frozen baseline alone is not evidence of quantum advantage.

## Shared-product DAG optimization

Repeated trig factors across the symbolic character polynomial are compiled
into a greedily shared multiplication DAG. Every distinct monomial is
independently expanded back into integer exponent vectors and compared
exactly to the original character polynomial. Reverse-mode VJP propagates
through both operands (including a repeated operand); no divisions or
gradient approximations are required. No optimality claim for the greedy DAG.

| Architecture | Trie multiplies | DAG multiplies | Forward + VJP speedup | End-to-end inference speedup |
|---|---:|---:|---:|---:|
| Phase 8 | 135 | 71 | 1.40–1.46x | 1.06–1.10x |
| Phase 64 | 556 | 153 | 3.10–3.15x | 1.25–1.30x |

The kernel runs on 384 actual hidden rows with 41 interleaved timing pairs
per checkpoint. Whole-model inference uses five interleaved complete passes
on each of four trained checkpoints. **81,296 held-out predictions
(4 x 20,324) preserved, with zero observed complete-logit discrepancy in
the FP32 model.** The 64-wire multiplication count decreased 72.48%.
These timings compare equivalent phase implementations, not phase vs
classical architecture. CPU binary is opt-in; portable NumPy execution is
available. No defaults or prior weights are replaced.

## Reproducibility

- [Frozen head receipts](evidence/axiom-ir-r6-continuum-head/training-receipt.json)
- [600-step full training receipts](evidence/axiom-ir-r6-continuum-full/full-training-receipt.json)
- [1,200-step receipts](evidence/axiom-ir-r6-continuum-wide/full-training-receipt.json)
- [Exact inference/VJP DAG receipts](evidence/axiom-ir-r6-continuum-wide/dag-receipt.json)
- [Scoped regression tests](evidence/axiom-ir-r6-continuum-wide/local-tests.txt)

Full training used PyTorch 2.8.0+cpu, NumPy 2.3.5 and single-thread CPU.
The benchmark scripts preserve the fixed data split and explicit seeds.
Native shared library can be rebuilt with:
```sh
cc -std=c99 -O3 -fPIC -shared -Wall -Wextra -Werror native/continuum_phase/phase_polynomial.c -lm -o native/continuum_phase/bin/linux-x86_64/libphase_polynomial.so
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/benchmark_continuum_causal_head.py --out docs/evidence/axiom-ir-r6-continuum-head
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/benchmark_continuum_full_training.py --out docs/evidence/axiom-ir-r6-continuum-full
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/benchmark_continuum_full_training.py --steps 1200 --arms phase,wide-phase,ry,gelu,classical-trig,ry-warm,gelu-warm --out docs/evidence/axiom-ir-r6-continuum-wide
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/benchmark_continuum_dag.py --weights docs/evidence/axiom-ir-r6-continuum-wide --out docs/evidence/axiom-ir-r6-continuum-wide/dag-receipt.json
```

This experiment does not establish STEM reasoning capability, scale to
pretrained billion-parameter models, fault-tolerant logical circuits or
an improvement to the 900-qubit DQI target. The next quality question is
whether geometry search that directly optimizes validation loss under a
matched compute budget can outperform these strong classical and RY
controls on a fresh corpus.

### Full retraining replay with the product DAG

The 1,200-update phase 8 and phase 64 arms were trained again from the same
initial checkpoint and identical batch order with the shared-product DAG.
All 16,531 learned FP32 parameters in each of four final checkpoints
(66,124 comparisons) are bit-identical to the trie-trained checkpoints,
and held-out NLL is identical. Whole training-step time improved
1.05–1.20x for phase 8 and **1.31–1.38x for phase 64**. Time-matched
classical GELU still has the better validation result. This is measured
whole-model training acceleration of the same model, not an architecture
quality win.

- [DAG full-training receipt](evidence/axiom-ir-r6-continuum-dag-training/full-training-receipt.json)
- [Exact matched replay](evidence/axiom-ir-r6-continuum-dag-training/matched-training-replay.json)

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python scripts/benchmark_continuum_full_training.py --steps 1200 --arms phase,wide-phase --dag --out docs/evidence/axiom-ir-r6-continuum-dag-training
PYTHONPATH=src python scripts/verify_continuum_training_replay.py --trie docs/evidence/axiom-ir-r6-continuum-wide --dag docs/evidence/axiom-ir-r6-continuum-dag-training
```

All 39 scoped regression tests passed, including dense independent state
checks, finite differences, native vs portable VJP, 64-qubit PhaseChart
crosschecks, PyTorch gradcheck and historical hybrid/CSS regressions.
