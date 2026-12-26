# Genuine causal hybrid quantum Transformer: first controlled character pilot

**Research-only, no promotion.** This is an actual trainable two-block causal Transformer with a simulated 8-qubit positionwise quantum feature circuit replacing one feed-forward block. Under the first matched experiment it does not outperform an equally trained classical Transformer on held-out perplexity, and the classical model is substantially stronger at matched active training wall time. It is not a full quantum Transformer, a physical quantum computer, a QEC threshold experiment or a large pretrained language model. Existing benchmarks, native binaries and model defaults remain unchanged.

## Architecture and data

Both arms use token and learned position embeddings, context length 24, model dimension 32, two pre-norm residual blocks, four-head masked causal self-attention using PyTorch scaled dot-product attention, first GELU FFN width 64, final LayerNorm and next-character softmax logits. The only architecture difference is the second positionwise FFN:

- Classical: 32→16→32 with GELU (16,555 trainable parameters overall).
- Hybrid: 32→8 + tanh input encoding, eight simulated qubits, 16 trainable RY angles, two layers of fixed nearest-neighbor CNOT gates, 23 measured expectation features (8 Z, 7 adjacent ZZ and 8 X), 23→32 output (16,531 overall).

The hybrid circuit implements the prior AXIOM-GTC `QuantumFeatures` architecture, merging adjacent initial input/trainable RY gates exactly by RY(a)RY(b)=RY(a+b) and constructing the resulting separable initial amplitudes. Both remaining real RY and entangling CNOT steps are actual numerical statevector operations. All shared and variant parameters, including embeddings, attention projections, quantum input projection, trainable circuit angles and output head, receive PyTorch gradients. The initial parameter seeds are identical for common modules; the first-seed hybrid angle vector moves by L2 0.46088 during training. This is ideal, differentiable, real-amplitude statevector simulation on CPU, not a physical QPU. The existing GTC MPS independently verifies actual state amplitudes; the existing adjoint verifies angle derivatives.

The pinned [public-domain Alice corpus](../benchmarks/data/qtoken_alice_normalized.txt.gz) is exactly the same data used by the earlier next-character pilot. Vocabulary: space + a–z (27 characters); 135,495 normalized characters; split boundaries `[0,94846,115170,135495]`. Training samples 24-character contexts and all shifted next-character targets, causal loss at every sequence position, within the train partition only. Validation and test use fixed contiguous nonoverlapping blocks of 24 target tokens; a partial last block is loss-masked. No cross-partition or cross-block evaluation contexts. All within-partition targets except the initial token are scored: 94,845 train-eligible, 20,323 validation, 20,324 test. These are character tokens, not modern subword LLM tokens; average context exposure is less than24 because block prefixes are included. One public-domain book and no independent corpus/domain generalization test.

## Comparison protocol

Both neural arms use the same 600 AdamW updates (lr .003, weight decay .01, gradient clipping norm1, batch16×24, 230,400 sampled target exposures), same seed and exact hashed random window-start schedule. Validation every100 updates and at training end, best validation NLL checkpoint selected; test never selects a model. An additional classical checkpoint continues the same model/optimizer and schedule until approximate equal **active training wall time** of the hybrid model (validation excluded from the budget, total fit including validation separately recorded). This compares both near-equal parameter/update budget and equal training-compute opportunity; continued classical gets more updates by design. A validation-tuned interpolated trigram count baseline scores the exact same held-out targets, bigram fallback on first position in each block. Tests verify future token changes cannot alter preceding logits, exact shared initialization, nonzero gradient propagation through both attention blocks and quantum input/angle/output parameters, checkpoint replay, and source/data hash integrity.

## First seed 261226: measured CPU results

[Primary receipt](../benchmarks/hybrid-quantum-transformer-receipt.json), SHA-256 `4d80993feb218bddb36a33d01dbdec4078c047e8d14e41c3d414115972e7d4d5`. CPU PyTorch 2.10.0+cpu, one thread, float32 training. The retained `.npz` checkpoint files in `benchmarks/data/qtransformer-checkpoints/` contain actual learned state tensors with no pickle code; the receipt records exact hashes and bytes.

| Method | Selected updates | Test NLL | Perplexity | Top-1 accuracy | Active training | Full test inference median |
|---|---:|---:|---:|---:|---:|---:|
| Classical Transformer matched | 600 | 1.992518 | 7.33398 | 40.8630% | 3.70846 s | 0.06582 s |
| Hybrid quantum Transformer matched | 600 | 1.995978 | 7.35940 | 40.9811% | 15.03813 s | 0.33223 s |
| Classical Transformer equal training wall | 2,054 | **1.720393** | **5.58672** | **48.4501%** | 15.04477 s | 0.06634 s |
| Interpolated trigram | count table | 1.774866 | 5.89949 | 44.2433% | 0.29861 s | 0.01310 s |

The hybrid has 24 fewer parameters (96 B, 0.145% fewer), approximately tied same-update quality with **0.35% worse perplexity** and 0.118 percentage-point better accuracy. It took **4.055× longer** to train and **5.047× longer** for full matched inference than same-update classical. Equal-wall classical used 788,736 training-target exposures in 2,054 updates and achieved about **24.087% lower perplexity** than hybrid with approximately the same active training time. Total fit including validation was 17.271s hybrid and 16.926s equal-wall classical. The validation-tuned trigram also beat the hybrid. This pilot does not establish a practical accuracy, speed, parameter-at-matched-quality or memory advantage.

| Payload/memory | Hybrid | Classical | Trigram |
|---|---:|---:|---:|
| Trainable parameter / count storage | 66,124 B | 66,220 B | 163,512 B |
| Whole-process peak Linux RSS (isolated run) | 320,236 KiB | 301,312 KiB | 297,980 KiB |

The full-process peaks include PyTorch/NumPy runtime and for classical its extended training, not just model weights. Quantum circuit statevector holds 256 real amplitude coefficients per token, 1,024 B in float32; autograd intermediates and model state are additional memory. Inference is five repeated full-test-block forward passes over identical 20,324 targets, excluding loss computation; it is not incremental cached decoding or physical hardware latency. Trigram uses counts and no trainable parameter-matched network. No energy or accelerator measurement.

## Independent seed 261227

The [independent second-seed receipt](../benchmarks/hybrid-quantum-transformer-second-seed.json) reruns the same architecture, data split, update protocol and validation selection with independent initialization and window schedule, without overwriting the initial receipt or its retained checkpoints. Second-seed checkpoint hashes are recorded; the second binary checkpoint files are not retained, and the same script can regenerate them.

| Method | Selected updates | Test NLL | Perplexity | Top-1 accuracy | Active training | Full test inference median |
|---|---:|---:|---:|---:|---:|---:|
| Classical matched | 600 | 1.982422 | 7.26030 | 40.4350% | 4.77460 s | 0.06564 s |
| Hybrid matched | 600 | 1.980792 | 7.24848 | 40.5481% | 16.41018 s | 0.48248 s |
| Classical equal training wall | 2,192 | **1.719659** | **5.58263** | **48.6617%** | 16.41560 s | 0.07368 s |

Second initialization reproduces near-tied same-update quality (this time hybrid perplexity is ~0.16% better), but classical wins at equal active wall in both seeds. The deterministic trigram remains unchanged. This is one corpus and two seeds, not statistical evidence of a universal architecture advantage. No promotion.

## Numerical validation and replay

Five FP64 circuit samples matched original `QuantumFeatures` feature values within 9.992e−16 and actual GTC MPS full complex amplitudes within 1.3531e−15. Angle-gradient difference vs existing independent adjoint 2.665e−15, data-input gradient independent centered finite-difference error 1.7381e−9. Tests also establish causal future isolation and exact checkpoint held-out metrics. Training used ideal expectations and no finite sampling, readout error, gate noise, or physical error-correction overhead. Earlier QEC/virtual simulator evidence is separate.

```sh
# In an isolated environment with Python 3.12, NumPy 2.3.5 and CPU PyTorch 2.10.0:
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  python benchmarks/hybrid_quantum_transformer.py --out /tmp/transformer-fresh.json \
  --checkpoint-dir /tmp/transformer-fresh-checkpoints --seed 261226
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_hybrid_quantum_transformer.py -v
```

The benchmark orchestrates isolated subprocess arms and measures active training budget separately from validation. On replay, wall-matched update count and timing vary; numerical metrics may vary with CPU/PyTorch versions. The saved first-seed checkpoints are hash-verified independent of training replay. The project keeps PyTorch an optional research dependency, not a new unconditional runtime dependency.

## Promotion decision and next gates

No promotion. A native differentiable circuit kernel or lower-cost quantum representation could improve simulator wall time, but the hybrid architecture would still need to demonstrate superior held-out quality at matched parameter/memory/compute including inference, against strong classical attention/FFN baselines across multiple corpora and seeds, and eventually realistic noise/sampling costs. The current result is an actual trainable hybrid Transformer feasibility benchmark, not a claim that quantum circuits intrinsically outperform classical Transformers.
