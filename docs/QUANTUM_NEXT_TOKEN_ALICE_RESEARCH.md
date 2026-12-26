# AXIOM-GTC 8-qubit trainable next-character predictor (first pilot, not promoted)

**Result:** a trainable numerical quantum-feature circuit now predicts next-character tokens on genuinely held-out prose, but it does not beat the stronger classical comparators. It is an opt-in research module; no existing simulator default, frozen QEC benchmark, native binary or production gate is modified.

## Data and comparison contract

The pinned corpus is Lewis Carroll's public-domain *Alice's Adventures in Wonderland* (1865), [Project Gutenberg ebook #11](https://www.gutenberg.org/ebooks/11), June 26, 2025 edition. The exact raw UTF-8 bytes downloaded from `https://www.gutenberg.org/cache/epub/11/pg11.txt` have SHA-256 `01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e`. Extract only the book body between Gutenberg markers, remove `[Illustration...]` markers, lowercase ASCII and collapse all nonletters into spaces. The normalized 135,495-byte public-domain corpus is stored as deterministic [gzip](../benchmarks/data/qtoken_alice_normalized.txt.gz) (43,914 bytes), SHA-256 `ab11b95e6c0150df76bad018f6f6593c6f361a2b0a72f04778403d2c7d736eed`; normalized uncompressed SHA-256 `d241af228e7dbb1a5a19c336132bf1569cba0199cfd99e73d03e23338f6277e0`. The [preparation script](../benchmarks/prepare_qtoken_corpus.py) verifies the exact local original and extraction.

Character vocabulary has 27 entries (space + a-z), with two preceding characters as input and one target. This is **character next-token prediction**, not subword tokenization or a general language model. Contiguous 70% / 15% / 15% splits are cut before generating contexts, so no window crosses split boundaries: 94,844 train, 20,322 validation, 20,323 untouched test targets; respectively 411, 369, 367 distinct context pairs. Counts per context aggregate exactly equivalent repeated training and test occurrences. Validation alone selects checkpoints and smoothing. The two neural models use the same deterministic sine/cosine token-pair encoding, same full-batch Adam update budget and same final test; the count baseline directly uses discrete context identity and deliberately has a larger table. The test corpus is not an independent author/domain. Two seeds characterize initialization sensitivity, not a population-wide statistical conclusion.

## Actual circuit and training

`QuantumFeatures` implements a new bounded batched numerical statevector path for this **8-qubit** real-amplitude circuit; there is no unrestricted use of the existing one-logical-qubit CSS sector. It initializes `|0>^8`, applies one data-dependent RY rotation per qubit, then two layers of eight trainable RY angles, each followed by seven nearest-neighbor CNOT gates in fixed alternating order (38 data/variational gates in total). Readout is 23 exact Pauli expectation features (8 Z, 7 adjacent ZZ and 8 X); a trainable softmax head maps to 27 next-character probabilities. Total trainable parameters: 16 circuit angles + 621 readout weights + 27 biases = **664**. The actual optimizer adjusts circuit angles through the exact parameter-shift derivative of expectation features, not a frozen feature map; first-seed final angle-vector change from initialization is 1.21885 in L2 norm. Adam learning rate .03, 24 full-batch iterations, selected checkpoint by validation NLL. An existing `MatrixProductState` execution independently reproduces the same exact 8-qubit gate sequence with max bond 16 and no truncation. For efficient training the new statevector implementation is real binary64 and bounded to 1024 examples per batch. It is a classical algorithm for simulating a restricted quantum circuit; it is not evidence for physical quantum advantage.

The matched classical tanh MLP has 675 parameters (8×18 hidden +18 hidden biases +18×27 output +27 biases), trained for the same 24 full-batch updates (not equal wall time). A stronger **192-update** version of the same model measures whether the equal-update result survives more ordinary classical optimization. A smoothed interpolated trigram count baseline selects 25 smoothing combinations on validation and uses 20,439 float64 count entries. Neither baseline uses test outcomes to tune the model.

## Held-out measurements, first seed 261226

| Method | Trainable params | Test NLL (nats) | Perplexity | Top-1 accuracy | Training | 367 unique-context inference median |
|---|---:|---:|---:|---:|---:|---:|
| Interpolated trigram | count table, 20,439 entries | **1.756107** | **5.78985** | **44.7276%** | 6.332 ms | 0.09253 ms |
| MLP, matched 24 updates | 675 | 2.514193 | 12.35663 | 30.4237% | 24.654 ms | 0.27604 ms |
| MLP, extended 192 updates | 675 | 2.127641 | 8.39504 | 39.6693% | 187.286 ms | 0.25711 ms |
| Ideal simulated quantum, 24 updates | 664 | 2.475873 | 11.89209 | 31.3782% | 15.344 s | 15.089 ms |

The quantum pilot slightly improves *at matched update count* over the small MLP: 3.76% lower perplexity, +0.955 percentage points in accuracy, only 1.63% fewer parameters. However, the quantum path was approximately **622× slower to train**, **54.66× slower to infer** than matched MLP in this single CPU experiment, and loses clearly to extended MLP/trigram on test accuracy/perplexity. Extended MLP has exactly the same parameter count and still trains about 82× faster than the quantum run. This does **not** justify promotion as a language-model optimization.

| Storage / memory evidence | Quantum | MLP | Trigram |
|---|---:|---:|---:|
| Parameter/count payload | 5,312 B | 5,400 B | 163,512 B |
| Whole-process peak Linux RSS from isolated run | 33,660 KiB | 31,696 KiB | 30,164 KiB |

The MLP RSS includes its extended training, and all RSS values include Python and NumPy. Quantum has 256 real statevector coefficients (2,048 B) per context; training processes all 411 unique train contexts; the MPS comparison stored 296 complex coefficients per sample for this circuit. Parameter payload is not model process memory, checkpoint JSON size or physical qubit resources. Inference timing measures five repeated matched evaluations over all 367 unique test contexts, **not** streaming per-token generation or a hardware latency claim. No energy measurement. All timing results are illustrative one-CPU results, not a guaranteed performance bound.

## Independent initialization seed 261227

| Method | Test NLL | Perplexity | Top-1 accuracy | Training | Inference median |
|---|---:|---:|---:|---:|---:|
| MLP matched | 2.518042 | 12.40429 | 28.8048% | 30.276 ms | 0.22652 ms |
| MLP extended | 2.122436 | 8.35146 | 39.6103% | see second receipt | see second receipt |
| Quantum | 2.490310 | 12.06501 | 31.0732% | 16.744 s | 17.531 ms |

This confirms the small matched-update improvement in a second initialization, and confirms the larger defeat by stronger classical models. The stronger count baseline is deterministic. Neither seed establishes generalization beyond this corpus, parameter-saving at matched accuracy or any quantum speed/physical advantage. The original seed-261226 receipt/checkpoint remains unchanged and is hashed by the independent second-seed receipt.

## Correctness and noise scope

The pinned [first run receipt](../benchmarks/qtoken-alice-receipt.json) contains the actual trained angle/readout checkpoints, per-epoch validation NLL, raw five-repeat inference timings and source/corpus hashes; its SHA-256 is `7ceeacba6e0a15a1df705b3438d8b7fbcba9656cb57df4cc4debd5542fe5ef35`. Existing GTC MPS independently reproduces five sampled trained-circuit architecture states (max amplitude error 1.5266e−15, zero discarded norm). Tests also compare four states and all 23 feature expectations against independent explicit full 256×256 Kronecker matrices, verify parameter-shift gradients against centered finite differences (receipt max error 2.9698e−9) and reconstruct the trained checkpoint's exact held-out metrics. The benchmark reports ideal expectations, not finite shots or actual noisy hardware.

A separate analytical independent measurement-bit-flip sensitivity check attenuates single-Pauli expectations by `(1−2p)` and adjacent ZZ by `(1−2p)^2`, with the **same frozen trained parameters** and test data. First seed test NLL at p=1%, 5%, 10%: 2.476682, 2.485213, 2.507580 vs ideal 2.475873. This only models independent readout-result flips; excludes gate noise, coherent error, realistic syndrome extraction, physical measurement cost, and actual fault-tolerant logical circuits. Not a QEC or physical-advantage experiment.

## Replay and next acceptance gates

```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/quantum_next_token.py --out /tmp/qtoken-alice-fresh.json
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/quantum_next_token.py --arm quantum --seed 261227 > /tmp/qtoken-second-quantum.json
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/quantum_next_token.py --arm mlp --seed 261227 > /tmp/qtoken-second-mlp.json
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_quantum_next_token.py -v
```

The [second-seed receipt](../benchmarks/qtoken-alice-second-seed.json) records independent initialization metrics and initial receipt hash; the original benchmark source and checkpoints are not overwritten. CPU times may vary. Next promotion would require higher-capacity 8–16-qubit circuit variants, fair wall-time and parameter/memory-at-matched-quality training against tuned MLP and n-gram, longer context and held-out corpora, additional seeds, exact correctness plus realistic sampling/noise-cost checks. A smaller parameter count alone is insufficient. None of these unverified future capabilities is claimed here.
