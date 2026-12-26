# Geometry-driven attention/FFN compression pilot (opt-in)

**Result:** direct bilinear QK geometry and train-input covariance reduce compression damage relative to a strong global truncated-SVD baseline on the actual trained classical and hybrid transformers. With continued train-only fine-tuning, the hybrid retained **30.107% fewer parameters** and the classical **20.103% fewer parameters** while satisfying the original frozen checkpoint's +0.005 validation/test NLL gate. Neither retained the quality of the respective dense model continued for the **same fine-tuning updates**. No generic compression superiority or production promotion; storage reduction is actual, total peak-RSS or speedup claims require separate evidence.

## Exact source and experimental control

Base GTC `9adc9a77b28cece1ff37be8bcd34ead111ed1b1c`; actual [first hybrid Transformer benchmark](HYBRID_QUANTUM_TRANSFORMER_RESEARCH.md) and its unchanged trained checkpoint receipt. We use its stronger classical wall-matched checkpoint (16,555 trainable parameters; held-out NLL1.720393), and original hybrid matched-update checkpoint (16,531; NLL1.995978). Same pinned public-domain Alice character corpus, vocabulary27, context24, same 94,845/20,323/20,324 train/validation/test-eligible targets and block masking. PyTorch CPU 2.10.0+cpu, float32 train/inference; rank matrix decompositions use float64. No model downloads, no frozen benchmark/default edits. Calibration is exactly 16 seeded TRAIN windows ×16 sequences ×24 positions (6,144 activation vectors per selected linear), and fine-tuning uses separate deterministic train-window seed with identical starts across methods and dense-control within architecture. Original checkpoint hashes, train calibration/window hashes, actual selected rank plans, all validation traces and exact stored checkpoint hashes appear in the [primary receipt](../benchmarks/geometric-transformer-compression-receipt.json), SHA-256 `77b13af59bac72d651e9cc2ad0899e715695828d46c575edfd754168f5b0fae1`.

## Methods

- **Strong classical SVD baseline:** compress the fused QKV matrix as a single joint input-subspace SVD (not three independently budgeted strawman Q/K/V projections), plus attention output and FFN matrices. A cost-constrained dynamic program considers discrete factor ranks and exact bias/parameter cost across all selected matrices, minimizing summed normalized discarded singular energy. It may keep some matrices dense. All factors are actual learned `right` and `left` matrices; forward never reconstructs a dense weight.
- **Geometry candidate:** Q and K are not independently matched in weight space. For head q/k affine matrices A,B (bias included by augmenting a token with constant1), attention score is the bilinear kernel `M=AᵀB` on token pairs. With train-only regularized uncentered augmented input covariance `C`, take SVD of `C^(1/2) M C^(1/2)`. Factor truncated kernel back through `C^(-1/2)` into trainable Q/K head projections, retain original V-head width and original `1/sqrt(8)` attention scale. Full-rank factorization reproduces the original affine head score and causal attention; reduced rank approximates the score geometry itself. V, output and FFN linears use weighted SVD of `W C_input^(1/2)` with the same factor backtransform. Regularization adds 1e-3 of mean input variance (floor1e-9) to nonnegative covariance eigenspectrum. Global discrete cost DP uses normalized weighted score/activation tail energy as the allocation heuristic. This optimizes a local proxy, not a proof of globally optimal task NLL or tensor-spectrum novelty.

Both methods run the same 20/25/30% total parameter-savings target grid, 300 AdamW updates (lr .0015, weight decay .01, clipped gradients) from actual original checkpoint compression, with matching dense-continued control. Validation at 0/100/200/300 chooses checkpoint. Among rank candidates that pass validation NLL ≤ frozen+0.005, select fewest parameters then validation NLL; if none, select lowest validation NLL for negative-result reporting. Test is evaluated only for original, dense control and one validation-selected rank candidate per method. Admission requires at least20% parameter reduction and both validation and test NLL no worse than original+0.005; strict secondary gate additionally requires validation and test no worse than equally fine-tuned dense+0.005. This separates compression plus extra training from matched-quality compression.

## Primary 300-update grid

| Architecture/method | Target savings | Actual parameters | Best validation NLL | Frozen validation gate |
|---|---:|---:|---:|---|
| Classical joint SVD | 20% | 13,227 | 1.853460 | Fail |
| Classical joint SVD | 25% | 12,395 | 1.900236 | Fail |
| Classical joint SVD | 30% | 11,563 | 1.957332 | Fail |
| Classical geometry | 20% | 13,227 | 1.815949 | Fail |
| Classical geometry | 25% | 12,387 | 1.843233 | Fail |
| Classical geometry | 30% | 11,579 | 1.873364 | Fail |
| Hybrid joint SVD | 20% | 13,203 | 2.008648 | Pass |
| Hybrid joint SVD | 25% | 12,371 | 2.039849 | Pass |
| Hybrid joint SVD | 30% | 11,571 | 2.047425 | Pass |
| Hybrid geometry | 20% | 13,208 | 2.001200 | Pass |
| Hybrid geometry | 25% | 12,377 | 2.009022 | Pass |
| Hybrid geometry | 30% | 11,554 | 2.015195 | Pass |

Validation selected each classical20% candidate despite gate failure (report negative result), and each hybrid30% candidate. Example geometry rank plans: classical Q/K head ranks4,4, V and attention outputs dense, FFN1 input/output ranks16,14; hybrid Q/K head ranks5,3, V block1 dense/block2 rank12, attention output ranks12,11, first FFN ranks15,9, final quantum input dense/output rank9. The 8-qubit quantum circuit itself is unchanged.

### Primary held-out quality and storage (20,324 targets)

| Architecture/checkpoint | Params | Parameter bytes | Test NLL | Test perplexity | Top-1 accuracy | Original gate / strict dense gate |
|---|---:|---:|---:|---:|---:|---|
| Classical frozen | 16,555 | 66,220 | 1.720393 | 5.58672 | 48.4501% | reference |
| Classical dense +300 | 16,555 | 66,220 | 1.680550 | 5.36851 | 49.9656% | control |
| Classical SVD20% +300 | 13,227 | 52,908 | 1.776788 | 5.91084 | 46.5804% | Fail / Fail |
| Classical geometry20% +300 | 13,227 | 52,908 | 1.734091 | 5.66378 | 48.1795% | Fail / Fail |
| Hybrid frozen | 16,531 | 66,124 | 1.995978 | 7.35940 | 40.9811% | reference |
| Hybrid dense +300 | 16,531 | 66,124 | 1.916894 | 6.79980 | 43.1903% | control |
| Hybrid SVD30% +300 | 11,571 | 46,284 | 1.980467 | 7.24613 | 41.2025% | Pass / Fail |
| Hybrid geometry30% +300 | **11,554** | **46,216** | **1.957878** | **7.08428** | **41.9701%** | **Pass / Fail** |

Hybrid geometry saves 30.107% parameters and 21.21% compressed NPZ checkpoint file bytes (54,062 vs68,612). Frozen NLL improves by .03810 but equally continued dense is better by .04098 NLL; compression does not explain the extra-training quality gain. Classical geometry has exactly the same 13,227 parameters as SVD with ~4.12× less frozen-reference NLL damage (+.01370 vs+.05639), but misses +.005 gate at 300 updates. Neither architecture satisfies strict matched dense gate. Hybrid geometry outperforms SVD on all three validation budgets in this pilot; this does not establish a general new geometry theorem or advantage across models.

## Extended classical experiment (validation-triggered, fixed ranks)

Both initial classical20% candidates missed the validation gate. The additional 900-update fine-tune was declared when their validation results arrived, before using their test outcomes for continuation; fixed initial 20% rank plans, no reranking, restarted from the original frozen checkpoint, exact same train-only schedule and dense control. [Extended receipt](../benchmarks/geometric-transformer-compression-extended-receipt.json) links the immutable initial receipt hash; original receipt remains intact.

| Classical checkpoint | Params | Validation NLL | Test NLL | Perplexity | Top-1 | Frozen gate / strict dense gate |
|---|---:|---:|---:|---:|---:|---|
| Dense +900 | 16,555 | 1.749623 | 1.667025 | 5.29639 | 50.1476% | control |
| SVD20% +900 | 13,227 | 1.803061 | 1.722627 | 5.59922 | 47.7957% | Fail / Fail |
| Geometry20% +900 | **13,227** | **1.784353** | **1.706640** | **5.51041** | **48.8339%** | **Pass / Fail** |

Geometry achieves the practical frozen-reference gate after 900 fine-tune updates: 20.103% parameter reduction, validation delta −.01349, heldout delta −.01375. Strong SVD narrowly misses validation tolerance by .000218 even though heldout delta +.00223 passes. Geometry still trails the equally continued dense by .03962 test NLL and .03473 validation NLL. Report as successful compression relative to frozen checkpoint with extra optimization, **not** compression at matched continued-dense quality. Additional fine-tuning is not free.

## Exact optional execution layout

A separate trainable-parameter-neutral `PaddedGeometricQKAttention` zero-pads reduced Q/K heads back to original value width before SDPA, preserving the exact mathematical dot products, causal mask and trained original attention scale, potentially selecting a faster equal-width CPU kernel. It intentionally increases transient attention representation width rather than adding weights. Same frozen selected geometry checkpoints, no retraining and identical state_dict. [Layout receipt](../benchmarks/geometric-attention-padding-receipt.json): all 20,324 argmax match for both architectures, max float32 probability difference 1.192e−6 classical / 8.643e−7 hybrid (floating kernel order, not bit-identical). Classical direct .113344 s → padded .085343 s (1.328× vs direct), hybrid direct .460070 s → padded .481499 s (0.955×, no win). Optional layout only; not a universal speed claim or additional compression. Full-rank affine geometry in FP64 is independently checked against original score and attention outputs to 1e−10/1e−11.

## Fresh matched inference latency and process RSS

The primary benchmark's high-water RSS was identical within each architecture (310,752 KiB classical; 332,128 KiB hybrid), potentially reflecting fork/exec of the large training orchestration process. Therefore a separate [lightweight-parent replay receipt](../benchmarks/geometric-compression-inference-replay.json) launches every checkpoint evaluation from a standard-library-only parent, preserving exact same held-out quality and model parameters. It reports five repeated full-test-block forward medians and isolated process peak RSS; no model training in that parent.

| Architecture/checkpoint | Forward seconds | Whole-process peak RSS KiB |
|---|---:|---:|
| Classical frozen | 0.063189 | 293,592 |
| Classical dense +300 | 0.056069 | 293,228 |
| Classical SVD20% +300 | 0.071415 | 293,924 |
| Classical geometry20% +300 | 0.109064 | 295,048 |
| Hybrid frozen | 0.362889 | 297,204 |
| Hybrid dense +300 | 0.380482 | 296,912 |
| Hybrid SVD30% +300 | 0.383224 | 297,340 |
| Hybrid geometry30% +300 | 0.442418 | 298,304 |

The first primary hybrid geometry timing (0.353s compressed vs0.369s frozen) did not repeat: the later replay is slower (0.442s vs0.363s). Classical compression also loses dense CPU inference performance at this small size; extra factor matmuls and changed attention kernel shape can offset lower parameter bytes. Neither method measured lower whole-process RSS. Therefore storage savings mean actual parameter payload/checkpoint bytes, **not** measured process RAM or reliable acceleration. Classical extended geometry checkpoint is 58,653 B versus original68,382 B (~14.23% smaller NPZ, while trained parameter payload is 20.10% smaller). The retained hybrid geometry NPZ is 21.21% smaller than original. These are small-model results with runtime overhead; large-model scaling remains untested.

## Reproduction

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/geometric_transformer_compression.py --out /tmp/geom-compress-fresh.json --checkpoint-dir /tmp/geom-compress-fresh-checkpoints
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/geometric_transformer_extended.py --out /tmp/geom-extended-fresh.json --checkpoint-dir /tmp/geom-extended-fresh-checkpoints
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/geometric_attention_padding_benchmark.py --out /tmp/geom-padding-fresh.json
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/geometric_compression_inference_replay.py --out /tmp/geom-inference-fresh.json
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p test_geometric_transformer_compression.py -v
```

Checkpoint files are NPZ numeric tensors, no pickle, hash-pinned by receipts. Source hashes, exact ranks and validation traces permit reconstruction without dense-weight materialization. Checkpoints retain only selected ranks and controls, not every unsuccessful grid run. PyTorch remains optional research dependency. Timings can vary with CPU and competing loads. No promotion to defaults, no cross-corpus/general model compression claim, no quantum hardware/advantage claim.
