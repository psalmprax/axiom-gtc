# Byte transformer decoding and correlated measurement design

## End-to-end CPU evaluation

The [byte model](../src/axiom_gtc/byte_decoder.py) is a causal transformer
with four heads, two layers, width 64, 48 positions and 101,376 trainable
parameters. Training updates all matrices and embeddings for 400 Adam
steps on 15,026 bytes from three local documents. A temporary checkpoint
is saved, reopened without pickle and checked tensor by tensor. Training
loss averaged 4.111 nats per byte for the first 20 steps and 2.311 for the
last 20. A separate 768-token evaluation slice scored 2.793. Document names,
content digests and raw timings are in the [run](../benchmarks/results/byte_decoder.json).

The [native decoder](../src/axiom_gtc/native_byte.py) performs one C call
per token with per-layer key/value state. It supports FP32 and FP16
weight storage with FP32 arithmetic. One layout executes row reductions.
The second layout stores 64 output weights for an input consecutively
and accumulates four 16-lane vectors without horizontal reductions.
Both precisions get this layout. A width divisible by 64 is required
for the second layout. Native paths require x86 AVX512F, FMA, F16C and
a compatible C compiler. The dense NumPy model works separately.

Each corpus supplies 24 nonoverlapping sequences with 48 next-byte labels
each. Tests compare six execution paths with rotating timing order. The
fastest median calibration layout for each precision was the blocked one.
The choice was frozen for the other two documents. Pairwise speed ratios
divide FP32 time by FP16 time for the same sequence, then take the median.

| Corpus | Top-1 agreement | Change in mean NLL | Paired speed ratio |
| --- | ---: | ---: | ---: |
| Calibration | 99.91% | −0.00000393 | 1.049× |
| Packed decode resolution | 100% | −0.00002403 | 0.972× |
| Optimal design and packed network | 100% | −0.00001674 | 1.057× |

Weight storage fell from 405,504 to 202,752 bytes. Native session buffers
require 51,392 additional bytes including 49,152 bytes for keys and values.
These are array sizes. Process memory, simultaneous benchmark copies and
compilation overhead are excluded. The admission test requires at least
98% agreement, NLL increase at most 0.005, lower weight storage, at least
1.25× paired speed and no p95 latency regression on every corpus.
**Keep FP32** for this configuration. The blocked FP32 decoder took median
1.013 and 0.961 ms per held-out sequence versus 5.539 and 5.240 ms in
the unfused NumPy reference. Kernel fusion and compression have different
effects. This is a small, single-seed, teacher-forced CPU benchmark.
It leaves GPU performance, long contexts and large pretrained models open.

## Continuous bias in a digital sensor

[Digitize](../src/axiom_gtc/continuous_design.py) models a real common
additive offset that stays fixed for the episode. Each channel has a
conditional interval and the same even integer quantum in input ticks.
Either output at a half-step is allowed. As bias increases, the lower and
upper digit bounds are monotone. Between consecutive threshold events the
joint box is constant and contained in either closed endpoint box. The
algorithm enumerates these events and removes contained boxes for the same
source. This exactly preserves the joint observation support under these
assumptions. Tests compare against an independent inverse-intersection
test for all possible triples on 24 small randomized problems.

The [cost experiment](../benchmarks/results/continuous_design.json) uses
seven channels, a shared bias from −12 to 12, quantum 4 and residual errors
bounded by one tick. Target labels equal source indices. All four policies
achieved zero worst-case diameter and the independent endpoint verifier
checked each policy. All 1,248 simulated episodes retained the true source.

| Sources | Expanded worlds | Independent-offset floor | Optimal cost | Worst readings |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 340 | 0 | 9 | 3 |
| 32 | 584 | 22 | 9 | 3 |
| 64 | 1,156 | 48 | 11 | 4 |
| 96 | 1,756 | 89 | 14 | 4 |

Tiled compatibility and replay limit temporary storage. The range planner
accepts up to 4,096 expanded worlds. The 96-source case took 210,271 action
visits under a 500,000 budget. Exact planning can still grow exponentially.
The result assumes one fixed scalar bias and independent residual intervals.
A drifting offset or multiple coupled errors require different support models.

## Reproduction

Run in AXIOM-GTC with NumPy and a C compiler.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -p test_byte_decoder.py
python -m unittest discover -s tests -p test_continuous_design.py
python benchmarks/bench_byte_decoder.py
python benchmarks/bench_continuous_design.py
```
