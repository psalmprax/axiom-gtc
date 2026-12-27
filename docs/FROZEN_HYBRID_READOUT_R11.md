# R11 frozen hybrid transformer readout compiler

This standalone experiment uses the actual trained 16k-parameter two-block 8-qubit-feature causal character Transformer in the GTC repository, not a proxy or fresh model. Both original Torch-trained and native-bridge-trained checkpoints, alongside their matched and extended-training classical controls, replay on the exactly pinned Alice split. All 20,324 held-out targets per checkpoint are evaluated with identical NumPy CPU attention, normalization, GELU, residual and output paths. PyTorch was unavailable, so no training or direct live Torch comparison was attempted. Historical Torch perplexities match the replay within 6e-8.

## Exact circuit justification
For each original readout Z_i, Z_iZ_{i+1}, X_i, conjugate backward through the last CNOT layer, expand through fixed RY angles (X→cosθ X+sinθ Z; Z→cosθ Z−sinθ X), and conjugate through the first CNOT layer. The initial RY rotations combine with data angles as a product of Bloch vectors (sin a, 0, cos a), so any Y term has exactly zero expectation. This is a parity/phase support proof, not approximate threshold pruning. Surviving X/Z Pauli terms are represented as products of eight local sin/cos values. In total 33 Y terms vanish, leaving 68 distinct monomials with a 106-node prefix trie. Compile the learned 32×23 output projection directly into coefficient vectors. All weights are frozen; changing weights requires recompilation. Numeric trigonometric evaluation is floating point, not an exact rational representation.

## Results
Three interleaved full corpus timed replays (single-thread OpenBLAS, shared/cloud CPU):

| Actual checkpoint | Native circuit | Portable compiled | Native compiled | Classical matched | Hybrid PPL | Classical matched PPL | Classical extended PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | .664 s | .323 s | .298 s | .275 s | 7.359395 | 7.333976 | 5.586724 |
| Native-trained | .704 s | .392 s | .553 s | .351 s | 7.359395 | 7.333976 | 5.595776 |

All 20,324 predictions per checkpoint exactly match incumbent argmax on each repeat; max logit absolute error ≤4.0e−15. Dense independent statevector circuit reference matched actual+random contexts within 3.6e−15. Faster portable route on both checkpoints (2.06× and 1.80×), native compiled second checkpoint regressed relative to portable so neither backend is universal. Calibrated isolated 384-row readout, 7 alternating trials: 19.09× and 19.34× median native compiled speedup over incumbent, measured without held-out labels. `select_readout` uses equality tolerance, at least 1.10× measured improvement, otherwise incumbent. Isolation calibration does not guarantee end-to-end speed, and measured end-to-end data confirm this limitation.

The Python trie batch stores 107×384×8 bytes vs 256×384×8 for a dense batch state array, not process RSS; native incumbent uses its own per-row execution, so no process-level memory improvement claimed. Native compiled C keeps 1025-value bounded stack and output monomial matrix; no universal speed/memory claim. The actual hybrid still does not beat a stronger classical model on perplexity. This is an exact-specialized classical execution of ideal quantum-inspired readouts, not hardware quantum advantage, not a full-scale LLM, and not a demonstration of improved QEC.

## Reproduction
From parent directory containing `axiom-ir-gtc/` and `r11-hybrid/`:

```sh
cc -O3 -fPIC -shared r11-hybrid/monomial_trie.c -o r11-hybrid/libmonomial_trie.so -lm
OPENBLAS_NUM_THREADS=1 PYTHONPATH=axiom-ir-gtc/src:r11-hybrid python r11-hybrid/test_readout.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=axiom-ir-gtc/src:r11-hybrid python r11-hybrid/replay.py --out r11-hybrid/receipt.json
```

Four tests include fresh independent dense statevector checks for random and exact special phases, fused projection, native vs portable, negative changed sign and invalid domain. Existing source and checkpoint hashes captured in receipt. `admission.json` records separate synthetic-hidden input calibration. Selection code was appended after full replay; therefore `receipt.json` binds earlier implementation prefix, whose frozen copy is `pauli_readout-replay-frozen.py`. The added selector does not alter either executor. Native binary source in `monomial_trie.c`, binary optional/rebuildable (Linux x86_64 in this experiment).
