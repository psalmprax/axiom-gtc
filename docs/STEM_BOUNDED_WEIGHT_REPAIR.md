# R³-inspired bounded weight repair (offline research)

Sources: [R³: One Model, Three Roles](https://arxiv.org/abs/2612.35479), [ASGM](https://arxiv.org/abs/2612.12732), [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954).
The December 2026 R³ preprint reports 56.8% higher mean repair score on its selection panel but only 8.3% with fresh sampling seeds. These are author results, not AXIOM results.

This study uses existing trained 59-feature proof-action rankers (two hybrid and two classical seeds), actual native eight-qubit quantum-feature simulation where applicable, and a finite fixed set of diagnostic low-rank perturbations. It does **not** implement the paper's self-editing editor or recursive self-improvement; no agent, verifier, execution permission, source or default is mutable. All model selection is offline. No general LLM or quantum advantage claim.

## Method

The only editable tensor is the 8×32 output projection of the ranker's MLP body. Diagnose low-margin training action-pairs (forced-action rollout labels); project the negative logistic-loss gradient by SVD to rank 1 or 2. Compare equal-norm, identically ranked random directions. Each rank is tested at 2.5%, 10%, 25%, and 50% of the original weight's Frobenius norm. Each checkpoint begins at the same frozen original; no gradient training loop or model-generated code. Fixed 16 candidates per checkpoint. All candidate metrics, including rejected and inferior branches, remain in an audit archive. Selection does not use either fresh panel.

Experiment 1 uses the existing training labels and familiar validation roots; no previously solved validation or training proof may become unsolved at cap 32. The original checkpoint wins ties. A lower pairwise validation loss may select a candidate offline even if the development proof counts and nodes tie; this is **not** proof-level improvement. Experiment 2 addresses saturated validation by diagnosing expensive or failed cap-16 searches on earlier disclosed positive panels, using a fixed equal-sized training-pair anchor. Development uses two other previously disclosed panels, excluding diagnostic root alpha classes. Preservation covers the original training and validation rows at cap 32. Select strictly better cap-16 development proof count or nodes, without forgetting. Different fixed-seed fresh test panels have 120 alpha-distinct positive roots each, excluding previously disclosed roots and the other prior test panel. These are synthetic mathematical families, not wholly novel real-world domains. Negative controls are the previously authored 16 constructive-invalid formulas; no invalid proof may be accepted.

## Results

128 candidate evaluations, 45 rejected by the preservation gate (25 and 20). Both hybrid seeds retained their original checkpoint in both experiments. Three classical research selections were made: two in experiment 1 (pairwise validation loss), one in experiment 2 (two fewer development nodes). All are offline artifacts, **not promoted**.

| Fresh panel | Seed | Cap | Base / candidate proved | Base / candidate nodes |
|---|---|---:|---|---|
| 1 | hybrid 261264 | 32 | 118 / 118 | 1182 / 1182 |
| 1 | hybrid 261265 | 32 | 118 / 118 | 1172 / 1172 |
| 1 | classical 261264 | 32 | 118 / 118 | 1181 / 1177 |
| 1 | classical 261265 | 32 | 119 / 119 | 1156 / 1156 |
| 2 | hybrid 261264 | 16 | 110 / 110 | 1068 / 1068 |
| 2 | hybrid 261265 | 16 | 110 / 110 | 1063 / 1063 |
| 2 | classical 261264 | 16 | 110 / 110 | 1065 / 1063 |
| 2 | classical 261265 | 16 | 109 / 109 | 1065 / 1065 |

All four second-panel checkpoints solved 120/120 at caps 32 and 128, including their unedited originals. No fresh proof was newly solved or forgotten by the selected patches. No negative control was proved. The closure heuristic solved 112/120 at cap 32 on panel 1 and 104/120 at cap 16 on panel 2; the unedited learned models already outperform this particular heuristic. This does not establish improvement over the stronger focused symbolic verifier used on the earlier independent authored panel. No demonstrated resource or latency win from editing, and no new hybrid improvement. The strongest evidence is the harm-prevention gate. Actual independent Lean 4.19 verification checked 620 + 480 axiom-free declarations (alternate proofs may represent the same theorem), rejecting incorrect and sorry controls. Five focused tests pass: bounded rank/norm, untouched weights and original, malformed patch rejection, forgetting detection, and actual native-vs-Torch scores after patching.

## Reproduction

Run from the root with CPU Torch, NumPy and the existing native ranker as in the earlier STEM proof benchmark. All generated checkpoints are opt-in test artifacts.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_bounded_weight_repair.py --out repair.json --checkpoints /tmp/repair-checkpoints --lean-out repair.lean
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/stem_bounded_repair_hard.py --out hard.json --checkpoints /tmp/hard-checkpoints --lean-out hard.lean
python benchmarks/stem_lean_verify.py --lean lean --files repair.lean hard.lean --out verified.json
PYTHONPATH=src python tests/test_stem_bounded_weight_repair.py
```

Full compressed receipts, summary hashes, proof exports, verification results and selected checkpoint binaries are committed. The initial Torch batch exceeded the native circuit's maximum; diagnostic gradients now use bounded 128-row batches. No existing checkpoint, architecture or benchmark is replaced. Further research should use genuinely independent problem families and include conventional constrained repair baselines before asserting any benefit.
