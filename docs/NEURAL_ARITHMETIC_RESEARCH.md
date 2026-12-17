# Neural arithmetic research roadmap

Initial milestone, not a neural network framework. Exact mathematical
integer convolution and neural network cross-correlation have related
sum-of-products structure, but input domains, overflow, numerical
precision, batching, memory layout, GPU and training constraints differ.

## Finite CPU pilot

Optional NumPy sparse-tap prototype, one-dimensional full linear
convolution, dense int64 input/output and <=256 nonzero kernel taps,
strict bound max|x|*sum|w| <= 2^63-1. It skips zero kernel taps with
vectorized shifts; this is a conventional sparse algorithm, not an
AXIOM-GTC native neural kernel or novel convolution theorem. It
provides a simple correctness and performance baseline for future
mathematical representation discovery. 100 seeded small tests matched
NumPy direct convolution, plus six benchmark cases verified.

Local shared CPU, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0+cpu,
single requested library thread, seven rotated median calls per case,
same prepared int64 inputs, output allocation/validation included.
SciPy direct exact int64 on these bounded inputs; SciPy FFT is rounded
floating-point output, checked for these instances only. PyTorch uses
float64 CPU conv1d with reversed kernel and full padding to match
linear convolution, includes conversions; not optimized quantized
inference or GPU. [Raw timing](neural-convolution-isolated.csv).
4096 signal/255 kernel/8 taps: 72.587 us vs SciPy direct 700.163 us
and rounded FFT 298.350 us (4.11x vs fastest tested baseline).
65536/1023/16: 708.035 us vs rounded FFT 2248.589 us (3.176x).
Dense 4096/255: 826.380 us vs 224.141 us fastest baseline (0.271x).
Do not claim universal convolution superiority. No real model,
CNN layer or end-to-end inference measurements.

## Acceptance gates

1. Native exact structured and dense baselines for batched 1D/2D/3D
   cross-correlation with stride, padding, dilation, groups and layouts.
   Compare optimized SciPy/NumPy, PyTorch/TensorFlow and vendor kernels.
2. Quantized INT8/INT4, accumulator/scale/zero-point semantics, exact
   weight structure detection, sparse and factorized alternatives,
   transformer linear layers and attention. Use representative real
   trained weights; include discovery/preprocessing and storage cost.
3. Distinguish lossless representation from approximate compression,
   check reference outputs and task accuracy, use holdout models.
4. CPU/GPU inference latency/throughput and model bytes, peak memory,
   energy with dedicated hardware; matched dtype and output semantics,
   optimized baselines and warm/cold timing. Training/backpropagation
   is a separate workstream; no claim of faster learning.

## Native CPU neural pilot (2026-12-17)

Native optional C ABI supports exact int8 cross-correlation in one, two
or three spatial dimensions (NCHW-style, groups, stride, symmetric
padding, dilation; padding denotes activation zero point), sparse
nonzero tap loops with clipped ranges, int64 outputs. Linear INT4
uses signed packed nibbles, one decoded weight row per output neuron,
int32 raw dot and int64 zero-point correction. INT8 linear uses
singleton spatial convolution. Logical 10M element and 200M
multiply-add limits; native C ABI expects disjoint buffers.
No native GPU, biases/scales or gradients in the C kernels.

Local strict C++17 isolated source build, NumPy/Torch single-thread
pilot: 120 randomized CNN cases, 80 packed INT4 cases, 24 attention
output/gradient checks, one trained model exact quantized comparison
(225 checks). Torch query-blocked attention is a separate differentiable
floating-point experiment; it does not accelerate the optimized SDPA
baseline and does not guarantee training memory savings since autograd
may retain all block intermediates. Torch CUDA unavailable locally.

The trained model is a 64-64-10 MLP on sklearn's digits dataset,
stratified 1347/450 train/test, seed 631, 40 epochs Adam. Float correct
437/450; quantized INT8 activations and INT4 weights correct 434/450,
442/450 prediction agreement. Native quantized outputs exactly match
NumPy integer reference with identical activation scales and biases.
Float32 weights 18944 B, zlib lossless 17707 B, INT4 weights 2368 B
(lossless relative to quantized values only); bias 296 B plus two
8-byte scales. No checkpoint format or model-size claim including
runtime overhead. Native full quantized batch 387.523 us vs NumPy
1694.115 us, not comparison to optimized quantized inference libraries.
Sparse native CNN timings vs Torch float64 including conversions:
1D 253.965 vs 666.456 us; 2D 147.688 vs 323.638; 3D 133.598 vs 345.561.
Dense controls: 3198.650 vs 652.885; 2323.656 vs 421.714;
2156.219 vs 382.486 us. Nine rotated medians, one sample per case.
Attention 1024 tokens 10352.588 vs 3426.697 us optimized SDPA.
Do not enable these experimental paths as general defaults.
No TensorFlow/GPU or real pretrained transformer result; no energy
counter. Full model throughput on controlled hardware remains open.

### Streaming tap refinement and stronger model comparison

The native convolution now validates the nonzero count and work limit
in a first scan, then streams nonzero weights directly into clipped
output regions. This removes the per-nonzero Tap vector. Six matched
old/new isolated cases, 13 randomized paired rounds, exact equality:
1D dense 2937.958 to 887.270 us (3.31x); 2D sparse 93.929 to 44.666
us; 3D cases near parity. No allocated tap metadata; not a measured
peak RSS reduction. [Raw timing](neural-native-streaming-isolated.csv).

[Reproduced final pilot](neural-trained-digits-isolated.jsonl) used
225 correctness checks, NumPy 2.3.5, sklearn 1.8.0, Torch 2.10.0+cpu.
Nine rotated full calls including allocation, validation and conversions.
Sparse CNN: 107.899/78.115/127.438 us vs Torch float64
652.103/414.602/374.132 us; dense native still slower. Digit model
accuracy unchanged from preceding pilot. Full quantized inference:
398.798 us for 450 inputs vs NumPy quantized reference 1669.004 us
(4.19x), but float32 Torch model 99.116 us (native quantized 4.02x
slower). Different precision/accuracy, no optimized quantized baseline.
Weight payload only: INT4 8x smaller than float32, zlib exact float
weight bytes 1.07x smaller. Float accuracy 97.11%, INT4/INT8 96.44%.
Batch throughput inferred from timed batch, not online serving.
Process peak RSS 384984 KiB includes training, PyTorch, NumPy and
inputs; not attributable to inference. Attention tiled 1024 token
11728.361 us vs SDPA 3266.922 us; peak tile scores 16x fewer than
naive dense scores but no proof of memory savings over fused SDPA.
The C++ neural backend has no backward kernel, native CUDA, SIMD
specialization or general framework graph integration.

Reproduce with GTC_NATIVE_LIBRARY set, PYTHONPATH=src:
python benchmarks/neural_trained_digits.py. Optional TensorFlow CPU
comparison and CUDA Torch attention harness in neural_frameworks.py;
CI job installs TensorFlow CPU 2.20.0 and verifies six grouped cases.
CUDA is not available on the local host; optional GPU harness uses
Torch CUDA, not a native AXIOM-GTC GPU backend. No energy estimate.
